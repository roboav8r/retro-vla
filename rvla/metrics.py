"""Scores episodes from RAM variables.

Uses the variable names ``health``, ``lives`` and ``score`` where a game defines them, and
the progress variables from its config.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from rvla.config import GameConfig
from rvla.events import Event
from rvla.session import EpisodeInfo, Step


@dataclass
class EpisodeMetrics:
    episode: int
    start_state: str
    frames: int = 0
    deaths: int = 0
    damage: int = 0
    score_gain: int = 0
    max_section: int = 0
    max_position: int = 0  # furthest position within max_section
    block: str = "?"


class MetricsListener:
    """Session listener that collects one ``EpisodeMetrics`` per episode."""

    def __init__(self, config: GameConfig) -> None:
        self._config = config
        self.episodes: list[EpisodeMetrics] = []

    def on_start(self, info: EpisodeInfo) -> None:
        self._current = EpisodeMetrics(info.number, info.start_state, max_section=-1)
        self._last: dict[str, int] | None = None

    def on_step(self, step: Step) -> None:
        now, last, metrics = step.ram, self._last, self._current
        metrics.frames += 1
        progress = self._config.progress
        reached = (now[progress.section_var], now[progress.position_var])
        if reached > (metrics.max_section, metrics.max_position):
            metrics.max_section, metrics.max_position = reached
            metrics.block = self._config.block_label(now)
        if last is not None:
            metrics.deaths += _drop(last, now, "lives")
            metrics.damage += _drop(last, now, "health")
            metrics.score_gain += _drop(now, last, "score")
        self._last = now

    def on_end(self, info: EpisodeInfo, events: list[Event]) -> None:
        self.episodes.append(self._current)

    def as_dicts(self) -> list[dict[str, Any]]:
        """Plain dictionaries, ready for JSON."""
        return [asdict(m) for m in self.episodes]


def _drop(before: dict[str, int], after: dict[str, int], name: str) -> int:
    return max(before.get(name, 0) - after.get(name, 0), 0)
