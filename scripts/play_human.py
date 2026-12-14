"""Play the game with a gamepad or the keyboard."""

from __future__ import annotations

import argparse

import numpy as np
import pygame

from rvla.actions import ActionMapper
from rvla.config import DEFAULT_CONFIG, DEFAULT_PLAY_CONFIG, load_config, load_play_config
from rvla.env import GameEnv
from rvla.gamepad import HumanInput
from rvla.live import LiveLoop
from rvla.recorder import EpisodeContext, Recorder
from rvla.session import Decision, Session, Source
from rvla.ui import Window


class HumanController:
    """Passes human input straight through."""

    def __init__(self, human: HumanInput) -> None:
        self._human = human

    def decide(self, frame: np.ndarray, frame_index: int) -> Decision:
        return Decision(self._human.read(), Source.HUMAN, allow_menu=True)

    def reset(self) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--play-config", default=DEFAULT_PLAY_CONFIG)
    parser.add_argument("--state", help="start state name (default: from the config)")
    parser.add_argument("--scale", type=int, help="window upscale (default: from the config)")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    parser.add_argument("--mute", action="store_true", help="play without sound")
    parser.add_argument(
        "--record",
        nargs="?",
        const="human",
        metavar="NAME",
        help="record to data/NAME-<time> (default name: human)",
    )
    args = parser.parse_args()
    config, play = load_config(args.config), load_play_config(args.play_config)

    env = GameEnv(config, state=args.state)
    recorder = None
    if args.record:
        print("Starting the recorder...")
        recorder = Recorder(config, play.record, args.record, EpisodeContext())
        print(f"Recording to {recorder.root}")
    window = Window(config.game.title, config.game.frame_size, args.scale or play.window.scale)
    human = HumanInput(play.pad, play.keyboard)
    listeners = (recorder,) if recorder else ()
    session = Session(env, ActionMapper(config), HumanController(human), play.rewind, listeners)
    loop = LiveLoop(session, env, human, window, play, sound=not args.mute)

    print(f"Pad: {human.pad_name or 'none found, using the keyboard'}")
    keys = [f"{key}={name}" for name, key in play.hotkeys if name != "next_start"]
    print("Hotkeys:", ", ".join(keys))
    print(f"That was bad, rewind: {play.pad.flag_button} or {'+'.join(play.pad.flag_chord)}")
    loop.run(args.max_frames)

    print(f"{loop.frames} frames: {loop.pacer.summary()}")
    if recorder:
        print("Saving...")
        print(f"Saved {recorder.close()} episodes to {recorder.root}")
    loop.close()
    env.close()
    pygame.quit()


if __name__ == "__main__":
    main()
