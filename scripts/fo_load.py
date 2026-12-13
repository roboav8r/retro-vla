"""Load recordings into FiftyOne, and optionally open the App."""

from __future__ import annotations

import argparse
import sys

from rvla.config import (
    DEFAULT_CONFIG,
    DEFAULT_CURATION_CONFIG,
    DEFAULT_PLAY_CONFIG,
    DEFAULT_POLICY_CONFIG,
    load_config,
    load_curation_config,
    load_play_config,
    load_policy_config,
)
from rvla.gpu import GpuBusyError
from rvla.policy import InProcessBackend, resolve_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--play-config", default=DEFAULT_PLAY_CONFIG)
    parser.add_argument("--policy-config", default=DEFAULT_POLICY_CONFIG)
    parser.add_argument("--curation-config", default=DEFAULT_CURATION_CONFIG)
    parser.add_argument(
        "--maps",
        nargs="+",
        metavar="KEY",
        help="add heatmaps of what the model depends on to these episodes (episode_key), or to "
        "those tagged 'maps' in the App with --maps tagged. About 4 s per second of play",
    )
    parser.add_argument("--embeddings", action="store_true", help="update the Embeddings dataset")
    parser.add_argument("--ckpt", help="model for --maps and --embeddings (default: the base)")
    parser.add_argument("--rebuild", action="store_true", help="start over, losing tags and edits")
    parser.add_argument("--launch", action="store_true", help="open the App afterwards")
    args = parser.parse_args()

    import fiftyone as fo

    from rvla import fo_dataset

    config = load_config(args.config)
    curation = load_curation_config(args.curation_config)
    data_dir = load_play_config(args.play_config).record.root
    dataset = fo_dataset.open_dataset(config, args.rebuild)
    added = fo_dataset.add_recordings(dataset, data_dir, config, curation)
    print(f"{len(added)} new episodes, {len(dataset)} in total")
    if not len(dataset):
        sys.exit("error: no finished recordings to show")

    if args.maps or args.embeddings:
        policy = load_policy_config(args.policy_config)
        backend = InProcessBackend(policy, resolve_checkpoint(args.ckpt, policy.base_checkpoint))
        try:
            if args.maps:
                keys = args.maps
                if keys == ["tagged"]:
                    keys = dataset.match_tags("maps").values("episode_key")
                unknown = set(keys) - set(dataset.values("episode_key"))
                if unknown or not keys:
                    sys.exit(f"error: no such episodes: {sorted(unknown) or 'none are tagged'}")
                fo_dataset.add_maps(dataset, data_dir, keys, backend, curation)
            if args.embeddings:
                images = fo_dataset.add_embeddings(dataset, data_dir, backend, curation)
                print(f"Embeddings: {len(images)} frames in {images.name}")
        finally:
            backend.close()
    fo_dataset.arrange_app(dataset)
    print("Saved views:", ", ".join(fo_dataset.save_views(dataset)))

    if args.launch:
        session = fo.launch_app(dataset)
        session.wait()


if __name__ == "__main__":
    try:
        main()
    except (GpuBusyError, FileNotFoundError) as error:
        sys.exit(f"error: {error}")
