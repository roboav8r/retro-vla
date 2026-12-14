"""Test checkpoints from the eval states and compare them.

A player is "base" (NitroGen as downloaded), a checkpoint path, or the label of an earlier
report in runs/evals. Finished reports are reused unless --redo is given.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from rvla.config import (
    DEFAULT_CONFIG,
    DEFAULT_EVAL_CONFIG,
    DEFAULT_PLAY_CONFIG,
    DEFAULT_POLICY_CONFIG,
    REPO_ROOT,
    load_config,
    load_eval_config,
    load_play_config,
    load_policy_config,
)
from rvla.env import GameEnv
from rvla.episodes import UnfinishedDatasetError, find_datasets, load_episodes
from rvla.eval import EvalReport, comparison_table, eval_starts, evaluate, human_report
from rvla.gpu import GpuBusyError
from rvla.policy import resolve_checkpoint
from rvla.recorder import EpisodeContext, Recorder
from rvla.serve import ServerStartError


def label_for(player: str) -> str:
    """``runs/round1-x/last.pt`` becomes ``round1-x-last``."""
    path = Path(player)
    return f"{path.parent.name}-{path.stem}" if path.suffix == ".pt" else player


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("players", nargs="+", metavar="PLAYER")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--play-config", default=DEFAULT_PLAY_CONFIG)
    parser.add_argument("--policy-config", default=DEFAULT_POLICY_CONFIG)
    parser.add_argument("--eval-config", default=DEFAULT_EVAL_CONFIG)
    parser.add_argument("--mode", choices=["step_locked", "realtime"], default="step_locked")
    parser.add_argument("--episodes", type=int, help="runs per state (default: from the config)")
    parser.add_argument("--frames", type=int, help="frames per run (default: from the config)")
    parser.add_argument("--no-record", action="store_true", help="do not record the runs")
    parser.add_argument("--no-human", action="store_true", help="leave out the human row")
    parser.add_argument("--redo", action="store_true", help="test again even if a report exists")
    parser.add_argument("--round", type=int, help="number stored with the recordings")
    args = parser.parse_args()

    config, play = load_config(args.config), load_play_config(args.play_config)
    policy = load_policy_config(args.policy_config)
    changes = {k: v for k in ("episodes", "frames") if (v := getattr(args, k)) is not None}
    settings = load_eval_config(args.eval_config).model_copy(update=changes)
    free_gb = shutil.disk_usage(REPO_ROOT).free / 1e9
    if free_gb < settings.min_free_disk_gb:
        sys.exit(f"error: only {free_gb:.1f} GB of disk free")
    size = f"{settings.frames}f-{settings.episodes}x-{args.mode}"
    folder = REPO_ROOT / "runs" / "evals" / size

    env = GameEnv(config)
    reports = []
    for player in args.players:
        label = label_for(player)
        path = folder / f"{label}.json"
        if path.exists() and not args.redo:
            report = EvalReport.load(path)
            if report.config_hash != config.hash:
                print(f"note: {label} was tested with another version of the game config")
            reports.append(report)
            continue
        checkpoint = resolve_checkpoint(
            None if player == "base" else player, policy.base_checkpoint
        )
        recorder = None
        if not args.no_record:
            run = {"mode": args.mode, "seed": policy.seed, **policy.model_dump(mode="json")}
            context = EpisodeContext(str(checkpoint), args.round, run)
            recorder = Recorder(config, play.record, f"eval-{label}", context)
        try:
            report = evaluate(
                label, checkpoint, env, policy, settings, play.rewind, args.mode, policy.seed,
                recorder,
            )  # fmt: skip
        finally:
            if recorder:
                recorder.close()
        print(f"Saved {report.save(folder)}")
        reports.append(report)

    if not args.no_human:
        people = []
        for root in find_datasets(play.record.root):
            if root.name.startswith(("eval-", "policy-", "coach-")):
                continue
            try:
                people += load_episodes(root)
            except UnfinishedDatasetError as error:
                print(f"Skipped: {error}")
        report = human_report(people, eval_starts(env, config), config, settings)
        report.save(folder)
        reports.append(report)
    env.close()
    table = comparison_table(reports)
    (folder / "comparison.md").write_text(table + "\n")
    print(f"\n{table}\n\nSaved {folder / 'comparison.md'}")


if __name__ == "__main__":
    try:
        main()
    except (GpuBusyError, ServerStartError, FileNotFoundError, ValueError) as error:
        sys.exit(f"error: {error}")
