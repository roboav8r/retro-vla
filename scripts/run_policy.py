"""Let the model play, and record it.

Step-locked mode pauses the emulator while the model thinks, so results do not depend on
speed. Real-time mode keeps the game at 60 fps and plans in another process.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys

import numpy as np
import pygame

from rvla.actions import ActionMapper
from rvla.audio import open_audio
from rvla.config import (
    DEFAULT_CONFIG,
    DEFAULT_PLAY_CONFIG,
    DEFAULT_POLICY_CONFIG,
    load_config,
    load_play_config,
    load_policy_config,
)
from rvla.controllers import RealtimeController, StepLockedController
from rvla.env import GameEnv
from rvla.gpu import GpuBusyError
from rvla.metrics import MetricsListener
from rvla.policy import InProcessBackend, RemoteBackend, resolve_checkpoint
from rvla.recorder import EpisodeContext, Recorder
from rvla.serve import ServerStartError, running_server
from rvla.session import Session
from rvla.ui import Pacer, Window


def pressed(emulator_action: np.ndarray, names: list[str]) -> str:
    """Names of the buttons held, for the on-screen line."""
    return " ".join(n for n, on in zip(names, emulator_action, strict=True) if on)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--play-config", default=DEFAULT_PLAY_CONFIG)
    parser.add_argument("--policy-config", default=DEFAULT_POLICY_CONFIG)
    parser.add_argument("--ckpt", help="checkpoint path (default: the base NitroGen model)")
    parser.add_argument("--mode", choices=["step_locked", "realtime"], default="step_locked")
    parser.add_argument("--state", help="start state name (default: from the config)")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=3600, help="limit per episode")
    parser.add_argument("--seed", type=int, help="noise seed (default: from the config)")
    parser.add_argument("--headless", action="store_true", help="no window, as fast as possible")
    parser.add_argument("--mute", action="store_true", help="play without sound")
    parser.add_argument("--allow-menu", action="store_true", help="let it press START and SELECT")
    parser.add_argument("--name", default="policy", help="record to data/NAME-<time>")
    parser.add_argument("--no-record", action="store_true", help="do not record")
    args = parser.parse_args()
    realtime = args.mode == "realtime"
    if realtime and args.headless:
        parser.error("--headless runs faster than real time, so use it with step_locked")

    config, play = load_config(args.config), load_play_config(args.play_config)
    policy = load_policy_config(args.policy_config)
    seed = policy.seed if args.seed is None else args.seed
    checkpoint = resolve_checkpoint(args.ckpt, policy.base_checkpoint)

    with contextlib.ExitStack() as cleanup:
        print("Loading the model...")
        if realtime:
            cleanup.enter_context(running_server(policy, checkpoint))
            backend = RemoteBackend(policy)
            controller = RealtimeController(policy, seed, backend, args.allow_menu)
        else:
            backend = InProcessBackend(policy, checkpoint)
            controller = StepLockedController(policy, seed, backend, args.allow_menu)
        cleanup.callback(backend.close)

        env = GameEnv(config, state=args.state)
        cleanup.callback(env.close)
        metrics = MetricsListener(config)
        recorder = None
        if not args.no_record:
            run = {"mode": args.mode, "seed": seed, **policy.model_dump(mode="json")}
            context = EpisodeContext(checkpoint=str(checkpoint), policy=run)
            recorder = Recorder(config, play.record, args.name, context)
            print(f"Recording to {recorder.root}")
        listeners = (metrics, recorder) if recorder else (metrics,)
        session = Session(env, ActionMapper(config), controller, play.rewind, listeners)

        window = audio = None
        pacer = Pacer(config.game.fps)
        if not args.headless:
            window = Window(config.game.title, config.game.frame_size, play.window.scale)
            cleanup.callback(pygame.quit)
            if not args.mute:
                audio = open_audio(env.audio_rate, env.native_fps, config.game.fps, play.audio)
            window.show(session.frame)
            pacer.restart()

        quit_key = pygame.key.key_code(play.hotkeys.quit) if window else None
        episodes, running = 0, True
        while running and episodes < args.episodes:
            step = session.step()
            if audio:
                audio.queue.push(env.get_audio())
            if window:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == quit_key
                    ):
                        running = False
                window.show(session.frame, [pressed(step.emulator_action, config.buttons) or "-"])
                pacer.wait()
            if step.done or session.frame_index >= args.max_frames:
                episodes += 1
                if episodes < args.episodes:
                    session.reset()
        session.end_episode()

        report = {"episodes": metrics.as_dicts(), "timing": controller.stats.summary()}
        if realtime:
            report["peak_vram_gb"] = backend.info()["peak_vram_gb"]
        else:
            import torch

            report["peak_vram_gb"] = torch.cuda.max_memory_reserved() / 1e9
        if window:
            report["display"] = pacer.summary()
        if audio:
            audio.close()
        if recorder:
            recorder.close()
            (recorder.root / "run.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (GpuBusyError, ServerStartError, FileNotFoundError) as error:
        sys.exit(f"error: {error}")
