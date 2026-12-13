"""Check a recording: reload it, replay every episode, and compare each frame."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

from rvla.config import DEFAULT_CONFIG, load_config
from rvla.env import GameEnv
from rvla.recorder import IMAGE_KEY, RAM_PREFIX, dataset_features, frame_hash

MIN_PSNR = 45.0  # dB; near-lossless video measures about 52 or more


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    error = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if error == 0 else float(10 * np.log10(255**2 / error))


def main() -> int:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="dataset folder, e.g. data/human-...")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    root = args.root.resolve()
    dataset = LeRobotDataset(f"local/{root.name}", root=root)

    for key, spec in dataset_features(config).items():
        if tuple(dataset.features[key]["shape"]) != tuple(spec["shape"]):
            print(f"error: {key} has shape {dataset.features[key]['shape']}", file=sys.stderr)
            return 1

    env = GameEnv(config)
    env.reset()
    columns = dataset.hf_dataset.with_format("numpy")
    failures = 0
    for index in range(dataset.num_episodes):
        name = f"episode_{index:06d}"
        sidecar = json.loads((root / "sidecars" / f"{name}.json").read_text())
        episode = dataset.meta.episodes[index]
        start, end = int(episode["dataset_from_index"]), int(episode["dataset_to_index"])
        rows = columns[start:end]
        env.set_state(gzip.decompress((root / "states" / f"{name}.state").read_bytes()))

        problems = []
        if end - start != sidecar["length"]:
            problems.append(f"length {end - start}, sidecar says {sidecar['length']}")
        quality, shifted = [], 0
        previous = None
        # A state does not redraw until stepped, so frame 0 itself cannot be replayed.
        for i in range(end - start - 1):
            frame, _, _, ram = env.step(rows["action_snes"][i].astype(np.uint8))
            if frame_hash(frame) != int(rows["frame_hash"][i + 1]):
                problems.append(f"frame {i + 1} differs from the replay")
                break
            if any(int(rows[RAM_PREFIX + k][i + 1]) != v for k, v in ram.items()):
                problems.append(f"RAM variables differ at frame {i + 1}")
                break
            image = dataset[start + i + 1][IMAGE_KEY].numpy()
            video = np.rint(image.transpose(1, 2, 0) * 255)
            quality.append(psnr(video, frame))
            # The stored video frame must match this moment better than the one before.
            if previous is not None and psnr(video, previous) > quality[-1]:
                shifted += 1
            previous = frame
        if shifted:
            problems.append(f"{shifted} video frames are misaligned")
        if quality and min(quality) < MIN_PSNR:
            problems.append(f"video quality drops to {min(quality):.1f} dB")
        failures += bool(problems)
        worst = f"{min(quality):.1f}" if quality else "n/a"
        parent = sidecar["parent_episode"]
        branch = "" if parent is None else f", branched from {parent}@{sidecar['branch_frame']}"
        status = "; ".join(problems) or "OK"
        print(f"episode {index}: {end - start} frames, worst PSNR {worst} dB{branch}: {status}")
    env.close()
    print("FAILED" if failures else f"All {dataset.num_episodes} episodes replay exactly.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
