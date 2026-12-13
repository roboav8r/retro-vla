"""Play the game with a gamepad or the keyboard."""

from __future__ import annotations

import argparse
import time

import numpy as np
import pygame

from rvla.actions import ActionMapper
from rvla.audio import open_audio
from rvla.config import DEFAULT_CONFIG, DEFAULT_PLAY_CONFIG, load_config, load_play_config
from rvla.env import GameEnv
from rvla.events import EventType
from rvla.gamepad import HumanInput
from rvla.recorder import EpisodeContext, Recorder
from rvla.session import Decision, Session, Source
from rvla.ui import Pacer, Window

MESSAGE_SECONDS = 2.0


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
    pacer = Pacer(config.game.fps)
    audio = None
    if not args.mute:
        audio = open_audio(env.audio_rate, env.native_fps, config.game.fps, play.audio)
    hotkeys = {pygame.key.key_code(key): name for name, key in play.hotkeys}

    print(f"Pad: {human.pad_name or 'none found, using the keyboard'}")
    print("Hotkeys:", ", ".join(f"{key}={name}" for name, key in play.hotkeys))

    running, paused, frames = True, False, 0
    message, message_until = "", 0.0

    def notify(text: str) -> None:
        nonlocal message, message_until
        print(text)
        message, message_until = text, time.monotonic() + MESSAGE_SECONDS

    window.show(session.frame)  # opening the window can stall, so do it before timing starts
    pacer.restart()
    while running and (args.max_frames is None or frames < args.max_frames):
        events = pygame.event.get()
        human.handle_events(events)
        for event in events:
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.CONTROLLERDEVICEREMOVED:
                paused = True
                notify("Pad disconnected")
            if event.type != pygame.KEYDOWN:
                continue
            match hotkeys.get(event.key):
                case "quit":
                    running = False
                case "pause":
                    paused = not paused
                    pacer.restart()
                    if audio:
                        audio.queue.clear()
                case "save_state":
                    name = time.strftime("save-%Y%m%d-%H%M%S")
                    try:
                        env.save_state_file(name)
                    except FileExistsError:
                        continue  # second press within the same second
                    session.log(EventType.SAVE_STATE, name=name)
                    notify(f"Saved {name}")
                case "mark_bad_episode":
                    session.log(EventType.MARK_BAD_EPISODE)
                    notify("Episode marked bad")
                case "reset":
                    session.reset()
                    notify("Reset")

        if not paused:
            step = session.step()
            frames += 1
            if audio:
                audio.queue.push(env.get_audio())
            if step.done:
                notify("Game over, restarting")
                session.reset()

        lines = [message] if time.monotonic() < message_until else []
        window.show(session.frame, [*lines, "PAUSED"] if paused else lines)
        pacer.wait()

    print(f"{frames} frames: {pacer.summary()}")
    session.end_episode()
    if recorder:
        print("Saving...")
        print(f"Saved {recorder.close()} episodes to {recorder.root}")
    if audio:
        print(f"Sound: {audio.queue.underruns} dropouts")
        audio.close()
    env.close()
    pygame.quit()


if __name__ == "__main__":
    main()
