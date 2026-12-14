"""Scores episodes from RAM variables.

Uses the variable names ``health``, ``lives`` and ``score`` where a game defines them, and
the progress variables from its config.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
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
    max_section: int = -1
    max_position: int = -1  # furthest position within max_section
    block: str = "?"
    distance: int = 0  # new ground covered, summed over sections
    sections_gained: int = 0
    boss_damage: int = 0
    frames_survived: int = 0  # until the first death
    _furthest: dict[int, int] = field(default_factory=dict, repr=False)
    _first_section: int | None = field(default=None, repr=False)

    def update(self, config: GameConfig, now: dict[str, int], last: dict[str, int] | None) -> None:
        """Account for one frame, given the RAM variables before it (None at the start)."""
        self.frames += 1
        progress = config.progress
        reached = (now[progress.section_var], now[progress.position_var])
        if reached > (self.max_section, self.max_position):
            self.max_section, self.max_position = reached
            self.block = config.block_label(now)
        self._cover_ground(config, *reached)
        if self._first_section is None:
            self._first_section = reached[0]
        self.sections_gained = self.max_section - self._first_section
        if last is not None:
            self.deaths += _drop(last, now, "lives")
            self.damage += _drop(last, now, "health")
            self.score_gain += _drop(now, last, "score")
            if last.get(progress.section_var) == now[progress.section_var]:
                self.boss_damage += _drop(last, now, "boss_health")
        if not self.deaths:
            self.frames_survived = self.frames

    def _cover_ground(self, config: GameConfig, section: int, position: int) -> None:
        while section in config.progress.continued_sections:
            section -= 1
        best = self._furthest.get(section, position)
        self.distance += max(position - best, 0)
        self._furthest[section] = max(best, position)

    def as_dict(self) -> dict[str, Any]:
        """The results, ready for JSON."""
        return {k: v for k, v in asdict(self).items() if not k.startswith("_")}


class MetricsListener:
    """Session listener that collects one ``EpisodeMetrics`` per episode."""

    def __init__(self, config: GameConfig) -> None:
        self._config = config
        self.episodes: list[EpisodeMetrics] = []

    def on_start(self, info: EpisodeInfo) -> None:
        self._current = EpisodeMetrics(info.number, info.start_state)
        self._last: dict[str, int] | None = None

    def on_step(self, step: Step) -> None:
        self._current.update(self._config, step.ram, self._last)
        self._last = step.ram

    def on_end(self, info: EpisodeInfo, events: list[Event]) -> None:
        self.episodes.append(self._current)

    def as_dicts(self) -> list[dict[str, Any]]:
        """Plain dictionaries, ready for JSON."""
        return [m.as_dict() for m in self.episodes]


def _drop(before: dict[str, int], after: dict[str, int], name: str) -> int:
    return max(before.get(name, 0) - after.get(name, 0), 0)
