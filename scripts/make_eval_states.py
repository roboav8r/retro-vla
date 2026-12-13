"""Build the eval states named in the config from raw saves, with equalized values."""

from __future__ import annotations

import argparse

import numpy as np

from rvla.config import DEFAULT_CONFIG, load_config
from rvla.env import GameEnv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    env = GameEnv(config)
    idle = np.zeros(len(config.buttons), dtype=np.uint8)
    for item in config.eval_states:
        env.load_state(item.source)
        for name, value in config.eval_normalize.items():
            env.set_ram_var(name, value)
        _, _, _, ram = env.step(idle)
        wrong = {k: ram[k] for k, v in config.eval_normalize.items() if ram[k] != v}
        if wrong or ram[config.progress.section_var] != item.section:
            raise SystemExit(f"error: {item.state}: unexpected values {ram}")
        try:
            env.save_state_file(item.state)
            status = "created"
        except FileExistsError:
            status = "exists "
        print(f"{status} {item.state:18s} {config.block_label(ram)}  x={ram['x']:<5d} {item.label}")
    env.close()


if __name__ == "__main__":
    main()
