"""Write training and validation allowlists from what was curated in FiftyOne."""

from __future__ import annotations

import argparse
import sys

from rvla.config import (
    DEFAULT_CONFIG,
    DEFAULT_CURATION_CONFIG,
    DEFAULT_PLAY_CONFIG,
    load_config,
    load_curation_config,
    load_play_config,
)
from rvla.splits import split_episodes, usable_episodes, write_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--play-config", default=DEFAULT_PLAY_CONFIG)
    parser.add_argument("--curation-config", default=DEFAULT_CURATION_CONFIG)
    parser.add_argument("--name", default="latest", help="writes data/splits/NAME-{train,val}.json")
    parser.add_argument("--view", help="only use episodes in this saved view")
    args = parser.parse_args()

    from rvla import fo_dataset

    config = load_config(args.config)
    split = load_curation_config(args.curation_config).split
    samples = fo_dataset.open_dataset(config)
    total = sum(samples.values("num_frames"))
    if args.view:
        samples = samples.load_saved_view(args.view)
    episodes = usable_episodes(samples, config, split)
    if not episodes:
        sys.exit("error: nothing left to train on. Check the tags, segments and start states.")
    train, val, rule = split_episodes(episodes, split)
    folder = load_play_config(args.play_config).record.root / "splits"
    for part, chosen in (("train", train), ("val", val)):
        path = folder / f"{args.name}-{part}.json"
        write_split(path, chosen, config, split, rule)
        minutes = sum(e.frames for e in chosen) / config.game.fps / 60
        print(f"{part}: {len(chosen)} episodes, {minutes:.1f} min -> {path}")
    share = sum(e.frames for e in episodes) / total
    print(f"Held out by {rule}. Using {share:.0%} of {total / config.game.fps / 60:.1f} min.")


if __name__ == "__main__":
    main()
