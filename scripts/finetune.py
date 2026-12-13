"""Fine-tune NitroGen on a split written by export_split.py."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from rvla.config import (
    DEFAULT_CONFIG,
    DEFAULT_PLAY_CONFIG,
    DEFAULT_POLICY_CONFIG,
    DEFAULT_TRAIN_CONFIG,
    REPO_ROOT,
    load_config,
    load_play_config,
    load_policy_config,
    load_train_config,
)
from rvla.gpu import GpuBusyError
from rvla.policy import resolve_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--play-config", default=DEFAULT_PLAY_CONFIG)
    parser.add_argument("--policy-config", default=DEFAULT_POLICY_CONFIG)
    parser.add_argument("--train-config", default=DEFAULT_TRAIN_CONFIG)
    parser.add_argument("--split", default="latest", help="uses data/splits/NAME-{train,val}.json")
    parser.add_argument("--init", help="checkpoint to start from (default: the base model)")
    parser.add_argument("--steps", type=int, help="override optim.steps")
    parser.add_argument("--directions", choices=["stick", "dpad"], help="override data.directions")
    parser.add_argument("--name", default="ft", help="writes to runs/NAME-<time>")
    args = parser.parse_args()

    config, policy = load_config(args.config), load_policy_config(args.policy_config)
    raw = load_train_config(args.train_config).model_dump()
    if args.steps:
        raw["optim"]["steps"] = args.steps
    if args.directions:
        raw["data"]["directions"] = args.directions
    train = load_train_config(args.train_config).model_validate(raw)
    init = resolve_checkpoint(args.init, policy.base_checkpoint)
    data_dir = load_play_config(args.play_config).record.root

    from rvla.train.dataset import load_split
    from rvla.train.finetune import finetune

    train_path, val_path = (
        data_dir / "splits" / f"{args.split}-{part}.json" for part in ("train", "val")
    )
    if not train_path.exists():
        sys.exit(f"error: {train_path} not found. Run scripts/export_split.py first.")
    train_split = load_split(train_path, data_dir, config)
    val_split = load_split(val_path, data_dir, config) if val_path.exists() else None
    if val_split is not None and not val_split.episodes:
        val_split = None
    run_dir = Path(REPO_ROOT) / "runs" / f"{args.name}-{time.strftime('%Y%m%d-%H%M%S')}"
    record = finetune(run_dir, init, train_split, val_split, config, policy, train)
    print(
        f"Done in {record['minutes']:.1f} min, peak {record['peak_vram_gb']:.1f} GB of VRAM. "
        f"Checkpoints are in {run_dir}"
    )


if __name__ == "__main__":
    try:
        main()
    except (GpuBusyError, FileNotFoundError) as error:
        sys.exit(f"error: {error}")
