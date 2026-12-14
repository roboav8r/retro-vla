"""List moments where the model failed, for ``scripts/dagger.py --failures``.

Takes the segments tagged "fix" in FiftyOne, or with --label every segment of that kind.
"""

from __future__ import annotations

import argparse
import json
import random
import sys

from rvla.config import DEFAULT_CONFIG, DEFAULT_PLAY_CONFIG, load_config, load_play_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--play-config", default=DEFAULT_PLAY_CONFIG)
    parser.add_argument("--label", nargs="+", default=[], help="e.g. death damage")
    parser.add_argument("--recording", help="only recordings whose name starts like this")
    parser.add_argument("--limit", type=int, default=20, help="pick this many at random")
    parser.add_argument("--name", default="latest", help="writes data/failures/NAME.json")
    args = parser.parse_args()

    from rvla import fo_dataset

    dataset = fo_dataset.open_dataset(load_config(args.config))
    points = fo_dataset.failure_points(dataset, args.label, args.recording)
    if not points:
        sys.exit('error: no failures found. Tag segments "fix" in the App, or use --label death.')
    found = len(points)
    if found > args.limit:
        points = random.Random(0).sample(points, args.limit)
    path = load_play_config(args.play_config).record.root / "failures" / f"{args.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(points, indent=1))
    print(f"{len(points)} of {found} failures -> {path}")


if __name__ == "__main__":
    main()
