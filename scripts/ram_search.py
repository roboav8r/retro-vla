"""Find a RAM variable while playing: say how it changed and the candidates narrow down."""

from __future__ import annotations

import argparse

import pygame

from rvla.actions import ActionMapper
from rvla.config import DEFAULT_CONFIG, load_config, load_play_config
from rvla.env import GameEnv
from rvla.gamepad import HumanInput
from rvla.ram import RamSearch
from rvla.ui import Pacer, Window

KEYS = {pygame.K_1: "up", pygame.K_2: "down", pygame.K_3: "changed", pygame.K_4: "same"}
RESET_KEY = pygame.K_0
SHOWN = 12


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--state", help="start state name (default: from the config)")
    args = parser.parse_args()
    config, play = load_config(args.config), load_play_config()

    env = GameEnv(config, state=args.state)
    mapper = ActionMapper(config)
    window = Window(f"{config.game.title}: RAM search", config.game.frame_size, play.window.scale)
    human = HumanInput(play.pad, play.keyboard)
    pacer = Pacer(config.game.fps)
    frame, _ = env.reset()
    search = RamSearch(env.read_memory())
    quit_key = pygame.key.key_code(play.hotkeys.quit)
    print("Keys: 1 up, 2 down, 3 changed, 4 same, 0 start over,", play.hotkeys.quit, "quit")

    running, status = True, "searching"
    while running:
        events = pygame.event.get()
        human.handle_events(events)
        for event in events:
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == quit_key:
                    running = False
                elif event.key == RESET_KEY:
                    search.reset(env.read_memory())
                    status = "started over"
                elif event.key in KEYS:
                    count = search.filter(KEYS[event.key], env.read_memory())
                    status = f"{KEYS[event.key]}: {count} left"
                    print(status)
                    if count <= SHOWN:
                        for c in search.candidates(SHOWN):
                            address = env.memory_base + c.offset
                            kind = "|u1" if c.width == 1 else "<u2"
                            print(f'  {{"address": {address}, "type": "{kind}"}}  now {c.value}')
        action = mapper.sanitize(human.read(), allow_menu=True)
        frame, _, done, _ = env.step(mapper.to_emulator(action))
        if done:
            frame, _ = env.reset()
        window.show(frame, [status])
        pacer.wait()
    env.close()
    pygame.quit()


if __name__ == "__main__":
    main()
