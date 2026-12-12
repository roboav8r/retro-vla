"""M1 check: run a seeded random agent headless and print the RAM variables."""

from __future__ import annotations

import argparse
import time

import numpy as np

from rvla.config import DEFAULT_CONFIG, load_config
from rvla.env import GameEnv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--frames", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    config = load_config(args.config)
    rng = np.random.default_rng(args.seed)
    # Leave out menu buttons: random START presses pause the game, so nothing would change.
    menu = [config.buttons.index(config.button_map[b]) for b in config.menu_buttons]
    env = GameEnv(config)
    _, info = env.reset()
    print("start", info)
    start = time.perf_counter()
    for i in range(1, args.frames + 1):
        action = rng.integers(0, 2, len(config.buttons), dtype=np.uint8)
        action[menu] = 0
        _, _, done, info = env.step(action)
        if i % 200 == 0:
            print(f"frame {i}", info)
        if done:
            print(f"episode ended at frame {i}")
            env.reset()
    print(f"{args.frames / (time.perf_counter() - start):.0f} fps")
    env.close()


if __name__ == "__main__":
    main()
