"""Coach the model: it plays, you take over when it goes wrong.

Press anything to take over. Let go, or press the handback button, to give control back.
Press the "that was bad" button to rewind and show it how. Everything is recorded, and your
part becomes training data.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import pygame

from rvla.actions import ActionMapper
from rvla.config import (
    DEFAULT_CONFIG,
    DEFAULT_PLAY_CONFIG,
    DEFAULT_POLICY_CONFIG,
    load_config,
    load_play_config,
    load_policy_config,
)
from rvla.controllers import policy_controller
from rvla.dagger import CoachController, coaching_report, point_at
from rvla.env import GameEnv
from rvla.episodes import load_episodes
from rvla.gamepad import HumanInput
from rvla.gpu import GpuBusyError
from rvla.live import LiveLoop
from rvla.policy import resolve_checkpoint
from rvla.recorder import EpisodeContext, Recorder
from rvla.serve import ServerStartError
from rvla.session import Session, StartPoint, load_start
from rvla.ui import Window


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--play-config", default=DEFAULT_PLAY_CONFIG)
    parser.add_argument("--policy-config", default=DEFAULT_POLICY_CONFIG)
    parser.add_argument("--ckpt", required=True, help='checkpoint path, or "base"')
    parser.add_argument("--round", type=int, required=True, help="number of this DAgger round")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--state", nargs="+", help="start states (default: coach_states)")
    start.add_argument("--failures", type=Path, help="file from scripts/export_failures.py")
    parser.add_argument("--speed", type=float, help="game speed (default: from the config)")
    parser.add_argument("--seed", type=int, help="noise seed (default: from the config)")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    parser.add_argument("--mute", action="store_true", help="no sound (slow play has none anyway)")
    args = parser.parse_args()

    config, play = load_config(args.config), load_play_config(args.play_config)
    policy = load_policy_config(args.policy_config)
    seed = policy.seed if args.seed is None else args.seed
    speed = args.speed or play.coach.speed
    checkpoint = resolve_checkpoint(
        None if args.ckpt == "base" else args.ckpt, policy.base_checkpoint
    )

    env = GameEnv(config)
    if args.failures:
        points = load_failures(
            env, args.failures, play.record.root, play.coach.failure_lead_seconds
        )
    else:
        names = args.state or config.coach_states
        held_back = {e.state for e in config.eval_states} & set(names)
        if held_back:
            print(f"note: episodes from {sorted(held_back)} are eval states, so not trained on")
        points = [load_start(env, name, config.eval_normalize) for name in names]

    with contextlib.ExitStack() as cleanup:
        cleanup.callback(pygame.quit)
        cleanup.callback(env.close)
        print("Loading the model...")
        model = cleanup.enter_context(policy_controller(policy, checkpoint, "realtime", seed))
        window = Window(config.game.title, config.game.frame_size, play.window.scale)
        human = HumanInput(play.pad, play.keyboard)
        coach = CoachController(model, human.read, play.pad, play.coach, config.menu_buttons)
        run = {"mode": "coach", "speed": speed, "seed": seed, **policy.model_dump(mode="json")}
        recorder = Recorder(
            config, play.record, "coach", EpisodeContext(str(checkpoint), args.round, run)
        )
        print(f"Recording to {recorder.root}")
        session = Session(env, ActionMapper(config), coach, play.rewind, (recorder,))
        coach.log = session.log

        at = -1

        def next_start() -> None:
            nonlocal at
            at = (at + 1) % len(points)
            session.start_from(points[at])
            loop.notify(f"Start {at + 1} of {len(points)}: {points[at].name}")
            loop.wait_for_player("Press anything to let the model play")

        loop = LiveLoop(
            session, env, human, window, play, speed, not args.mute,
            on_rewind=coach.take_over, on_next=next_start,
            status=lambda: "YOU" if coach.in_control else "MODEL",
        )  # fmt: skip
        next_start()
        print(f"Pad: {human.pad_name or 'none found, using the keyboard'}")
        print("Hotkeys:", ", ".join(f"{key}={name}" for name, key in play.hotkeys))
        print(
            f"Take over: press anything. Hand back: {play.coach.handback_button}, or let go. "
            f"That was bad: {play.pad.flag_button} or {'+'.join(play.pad.flag_chord)}"
        )
        loop.run(args.max_frames)
        loop.close()
        print("Saving...")
        saved = recorder.close()
    print(f"{loop.frames} frames: {loop.pacer.summary()}")
    print(f"Saved {saved} episodes to {recorder.root}")
    if saved:
        report = coaching_report(load_episodes(recorder.root))
        report["timing"] = model.stats.summary()
        (recorder.root / "run.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))


def load_failures(env: GameEnv, path: Path, data_dir: Path, lead: float) -> list[StartPoint]:
    """Rebuild the moments just before each failure by replaying its recording."""
    points = []
    for item in json.loads(path.read_text()):
        episode = load_episodes(data_dir / item["recording"])[item["episode"]]
        frame = max(item["frame"] - round(lead * episode.fps), 1)
        points.append(point_at(env, episode, frame))
    if not points:
        raise ValueError(f"{path} lists no failures")
    return points


if __name__ == "__main__":
    try:
        main()
    except (GpuBusyError, ServerStartError, FileNotFoundError, ValueError) as error:
        sys.exit(f"error: {error}")
