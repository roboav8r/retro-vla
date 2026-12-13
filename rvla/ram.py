"""Narrow down RAM addresses by how their values change."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

COMPARISONS: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "up": np.greater,
    "down": np.less,
    "changed": np.not_equal,
    "same": np.equal,
}
_DTYPES = {1: "|u1", 2: "<u2"}


@dataclass(frozen=True)
class Candidate:
    offset: int
    width: int  # bytes
    value: int


class RamSearch:
    """Keeps the addresses, read as 1- and 2-byte values, that fit every observation."""

    def __init__(self, memory: np.ndarray) -> None:
        self.reset(memory)

    def reset(self, memory: np.ndarray) -> None:
        """Start over from this snapshot."""
        self._values = _read(memory)
        self._alive = {w: np.ones(len(v), dtype=bool) for w, v in self._values.items()}

    def filter(self, comparison: str, memory: np.ndarray) -> int:
        """Keep addresses that changed this way since the last snapshot. Returns the count."""
        new = _read(memory)
        for width, values in new.items():
            self._alive[width] &= COMPARISONS[comparison](values, self._values[width])
        self._values = new
        return len(self)

    def __len__(self) -> int:
        return sum(int(alive.sum()) for alive in self._alive.values())

    def candidates(self, limit: int) -> list[Candidate]:
        """The first few surviving addresses."""
        found = [
            Candidate(int(i), width, int(self._values[width][i]))
            for width, alive in self._alive.items()
            for i in np.flatnonzero(alive)[:limit]
        ]
        return sorted(found, key=lambda c: (c.offset, c.width))[:limit]


def _read(memory: np.ndarray) -> dict[int, np.ndarray]:
    raw = memory.tobytes()
    wide = np.empty(len(raw) - 1, dtype=np.uint16)
    for start in (0, 1):  # 16-bit values can sit at odd addresses
        part = np.frombuffer(raw, _DTYPES[2], count=(len(raw) - start) // 2, offset=start)
        wide[start::2] = part
    return {1: memory.copy(), 2: wide}
