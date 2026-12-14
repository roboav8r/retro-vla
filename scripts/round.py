"""One DAgger round, in two halves with you in between.

``review`` tests a checkpoint, loads the runs into FiftyOne and lists its failures. Then you
coach it with ``scripts/dagger.py``. ``train`` adds your corrections to all earlier data,
trains, and compares the new checkpoint with the old one.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from rvla.config import DEFAULT_CONFIG, DEFAULT_PLAY_CONFIG, REPO_ROOT, load_play_config
from rvla.dagger import coaching_report
from rvla.episodes import UnfinishedDatasetError, find_datasets, load_episodes


def run(script: str, *args: object) -> None:
    """Run one of our scripts and stop the round if it fails."""
    command = [sys.executable, str(REPO_ROOT / "scripts" / f"{script}.py"), *map(str, args)]
    print(f"\n== {script} {' '.join(map(str, args))}", flush=True)
    if code := subprocess.run(command, cwd=REPO_ROOT).returncode:
        sys.exit(f"error: {script} failed ({code})")


def optional(name: str, value: object) -> list[object]:
    return [] if value is None else [name, value]


def review(args: argparse.Namespace) -> None:
    sizes = optional("--frames", args.frames) + optional("--episodes", args.episodes)
    game = ["--config", args.config]
    run("eval", args.ckpt, *game, "--round", args.round, *sizes)
    run("fo_load", *game)
    print(
        "\nNow coach it. From the usual start points:\n"
        f"  python scripts/dagger.py --ckpt {args.ckpt} --round {args.round}\n"
        "or just before its deaths in the test:\n"
        "  python scripts/export_failures.py --label death --recording eval-\n"
        f"  python scripts/dagger.py --ckpt {args.ckpt} --round {args.round} "
        "--failures data/failures/latest.json\n"
        "Then train:\n"
        f"  python scripts/round.py train --ckpt {args.ckpt} --round {args.round}"
    )


def coached_episodes(data_dir: Path, number: int) -> list:
    """Every episode recorded while coaching in this round."""
    found = []
    for root in find_datasets(data_dir):
        sidecar = root / "sidecars" / "episode_000000.json"
        if not root.name.startswith("coach-") or not sidecar.exists():
            continue
        if json.loads(sidecar.read_text())["dagger_round"] == number:
            try:
                found += load_episodes(root)
            except UnfinishedDatasetError as error:
                print(f"Skipped: {error}")
    return found


def train(args: argparse.Namespace) -> None:
    coached = coached_episodes(load_play_config(args.play_config).record.root, args.round)
    if not coached:
        sys.exit(f"error: no coaching recorded for round {args.round}. Run scripts/dagger.py.")
    coaching = coaching_report(coached)
    print("Coaching:", json.dumps(coaching, indent=1))
    name, game = f"round{args.round}", ["--config", args.config]
    runs = REPO_ROOT / "runs"
    run("fo_load", *game)
    run("export_split", *game, "--name", name)
    before = set(runs.glob(f"{name}-*"))
    init = optional("--init", args.init)
    run("finetune", *game, "--split", name, "--name", name, *init, *optional("--steps", args.steps))
    (trained,) = set(runs.glob(f"{name}-*")) - before
    checkpoint = (trained / "last.pt").relative_to(REPO_ROOT)
    sizes = optional("--frames", args.frames) + optional("--episodes", args.episodes)
    run("eval", args.ckpt, checkpoint, *game, "--round", args.round, *sizes)
    run("fo_load", *game)

    record = {
        "round": args.round,
        "coached_checkpoint": args.ckpt,
        "coaching": coaching,
        "new_checkpoint": str(checkpoint),
    }
    folder = runs / "rounds"
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(record, indent=1))
    print("\nHelp needed per minute of model play (lower is better):")
    for path in sorted(folder.glob("round*.json")):
        past = json.loads(path.read_text())
        rates = past["coaching"]
        print(
            f"  round {past['round']}: {rates['takeovers_per_min']} takeovers, "
            f"{rates['bad_flags_per_min']} bad flags  ({past['coached_checkpoint']})"
        )
    print(f"\nNew checkpoint: {checkpoint}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["review", "train"])
    parser.add_argument("--ckpt", required=True, help="the checkpoint being coached")
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--play-config", default=DEFAULT_PLAY_CONFIG)
    parser.add_argument("--init", help="train from this checkpoint (default: the base model)")
    parser.add_argument("--steps", type=int, help="training steps (default: from the config)")
    parser.add_argument("--frames", type=int, help="frames per test run")
    parser.add_argument("--episodes", type=int, help="test runs per state")
    args = parser.parse_args()
    {"review": review, "train": train}[args.step](args)


if __name__ == "__main__":
    main()
