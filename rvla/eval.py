"""Tests checkpoints from fixed start states, and compares them with each other and people."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rvla.actions import ActionMapper
from rvla.config import EvalConfig, GameConfig, PolicyConfig, RewindConfig
from rvla.controllers import Mode, policy_controller
from rvla.env import GameEnv
from rvla.episodes import Episode
from rvla.metrics import EpisodeMetrics, MetricsListener
from rvla.provenance import git_commit
from rvla.session import Session, SessionListener, StartPoint, load_start

HUMAN = "human"


@dataclass
class EvalReport:
    """Results of one player on the eval states. One line per run in ``episodes``."""

    label: str
    checkpoint: str | None
    mode: str
    frames: int
    seed: int | None
    config_hash: str
    git_commit: str
    episodes: list[dict[str, Any]]
    timing: dict[str, float]

    def save(self, folder: Path) -> Path:
        """Write ``<label>.json`` and ``<label>.csv``."""
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.label}.json"
        path.write_text(json.dumps(asdict(self), indent=1))
        if self.episodes:
            with open(path.with_suffix(".csv"), "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(self.episodes[0]))
                writer.writeheader()
                writer.writerows(self.episodes)
        return path

    @staticmethod
    def load(path: Path) -> EvalReport:
        return EvalReport(**json.loads(path.read_text()))


def eval_starts(env: GameEnv, config: GameConfig) -> list[StartPoint]:
    """The eval states, loaded."""
    return [load_start(env, item.state) for item in config.eval_states]


def evaluate(
    label: str,
    checkpoint: Path,
    env: GameEnv,
    policy: PolicyConfig,
    settings: EvalConfig,
    rewind: RewindConfig,
    mode: Mode = "step_locked",
    seed: int = 0,
    recorder: SessionListener | None = None,
    progress: Callable[[str], None] = print,
) -> EvalReport:
    """Play every eval state ``settings.episodes`` times for a fixed number of frames."""
    config = env.config
    starts = eval_starts(env, config)
    metrics = MetricsListener(config)
    listeners = (metrics, recorder) if recorder else (metrics,)
    with policy_controller(policy, checkpoint, mode, seed) as controller:
        session = Session(env, ActionMapper(config), controller, rewind, listeners)
        pacer = None
        if mode == "realtime":
            from rvla.ui import Pacer

            pacer = Pacer(config.game.fps)
        for attempt in range(settings.episodes):
            for start in starts:
                session.start_from(start)
                if pacer:
                    pacer.restart()
                while session.frame_index < settings.frames and not session.done:
                    session.step()
                    if pacer:
                        pacer.wait()
            progress(f"{label}: {attempt + 1} of {settings.episodes} rounds done")
        session.end_episode()
        timing = controller.stats.summary()
    return EvalReport(
        label=label,
        checkpoint=str(checkpoint),
        mode=mode,
        frames=settings.frames,
        seed=seed,
        config_hash=config.hash,
        git_commit=git_commit(),
        episodes=metrics.as_dicts(),
        timing=timing,
    )


def human_report(
    episodes: Sequence[Episode], starts: Sequence[StartPoint], config: GameConfig, ev: EvalConfig
) -> EvalReport:
    """Score people over the same number of frames, from when they passed each eval state.

    They arrive with whatever health they have, so this is a yardstick, not an equal test.
    """
    section_var, position_var = config.progress.section_var, config.progress.position_var
    rows = []
    for episode in episodes:
        if episode.source != HUMAN or episode.is_marked_bad:
            continue
        for start in starts:
            near = (episode.ram[section_var] == start.ram[section_var]) & (
                np.abs(episode.ram[position_var] - start.ram[position_var]) <= ev.human_radius
            )
            passed = np.flatnonzero(near)
            if not len(passed):
                continue
            # Leave when they leave, so waiting there (an intro, say) does not count.
            gaps = np.flatnonzero(np.diff(passed) > 1)
            first = int(passed[gaps[0]] if len(gaps) else passed[-1])
            if first + ev.frames > len(episode):
                continue
            result = EpisodeMetrics(episode.index, start.name)
            last = None
            for i in range(first, first + ev.frames):
                now = {name: int(values[i]) for name, values in episode.ram.items()}
                result.update(config, now, last)
                last = now
            rows.append(result.as_dict())
    return EvalReport(HUMAN, None, HUMAN, ev.frames, None, config.hash, git_commit(), rows, {})


_COLUMNS: dict[str, Callable[[dict[str, Any]], float]] = {
    "distance": lambda e: e["distance"],
    "sections": lambda e: e["sections_gained"],
    "damage/1k": lambda e: 1000 * e["damage"] / max(e["frames"], 1),
    "deaths": lambda e: e["deaths"],
    "survived": lambda e: e["frames_survived"] / max(e["frames"], 1),
    "boss hits": lambda e: e["boss_damage"],
}


def by_state(report: EvalReport, column: str) -> dict[str, float]:
    """The mean of a column for each start state."""
    values = defaultdict(list)
    for episode in report.episodes:
        values[episode["start_state"]].append(_COLUMNS[column](episode))
    return {state: float(np.mean(v)) for state, v in values.items()}


def paired_difference(report: EvalReport, base: EvalReport, column: str) -> tuple[float, float]:
    """Mean difference over the start states both have, and its standard error."""
    a, b = by_state(report, column), by_state(base, column)
    shared = sorted(a.keys() & b.keys())
    if len(shared) < 2:
        return float("nan"), float("nan")
    difference = np.array([a[s] - b[s] for s in shared])
    return float(difference.mean()), float(difference.std(ddof=1) / len(shared) ** 0.5)


def comparison_table(reports: Sequence[EvalReport]) -> str:
    """Markdown: averages per player, change against the first one, and distance per state."""
    reports = [r for r in reports if r.episodes]
    if len({r.frames for r in reports}) > 1:
        raise ValueError("these reports used different frame budgets and cannot be compared")
    base = reports[0]
    lines = [
        f"{base.frames} frames per run. Averages over start states. In brackets: change against "
        f"{base.label}, ± one standard error over the states.",
        "",
        "| player | runs | " + " | ".join(_COLUMNS) + " | no plan |",
        "|---" * (len(_COLUMNS) + 3) + "|",
    ]
    for report in reports:
        cells = []
        for column in _COLUMNS:
            mean = np.mean(list(by_state(report, column).values()))
            digits = 0 if column == "distance" else 2
            cell = f"{mean:.{digits}f}"
            if report is not base:
                change, error = paired_difference(report, base, column)
                cell += f" ({change:+.{digits}f} ± {error:.{digits}f})"
            cells.append(cell)
        empty = report.timing.get("empty_queue_pct")
        cells.append("" if empty is None else f"{empty:.1f}%")
        name = f"{report.label} ({report.mode})" if report.mode == "realtime" else report.label
        lines.append(f"| {name} | {len(report.episodes)} | " + " | ".join(cells) + " |")
    states = sorted({s for r in reports for s in by_state(r, "distance")})
    lines += ["", "Distance by state:", "", "| state | " + " | ".join(r.label for r in reports)]
    lines[-1] += " |"
    lines.append("|---" * (len(reports) + 1) + "|")
    for state in states:
        found = [by_state(r, "distance").get(state) for r in reports]
        cells = ["" if v is None else f"{v:.0f}" for v in found]
        lines.append(f"| {state} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
