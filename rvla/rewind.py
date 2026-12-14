"""The menu after "that was bad": pick the moment to go back to, then why."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from rvla.actions import BUTTON_INDEX, BUTTON_PRESS_THRESHOLD, J_LEFT, NUM_BUTTONS
from rvla.config import RewindConfig
from rvla.session import Snapshot

_DIRECTIONS = ("DPAD_LEFT", "DPAD_RIGHT", "DPAD_UP", "DPAD_DOWN")
_CONFIRM, _BACK = "SOUTH", "EAST"


class Presses:
    """Turns held buttons into single presses. Held directions repeat, and the stick counts."""

    def __init__(self, held: np.ndarray, config: RewindConfig, now: float) -> None:
        self._config = config
        self._held = self._names(held)  # what is already down must be let go first
        self._repeat_at = {name: float("inf") for name in self._held}

    def update(self, action: np.ndarray, now: float) -> set[str]:
        """Buttons that were pressed since the last call."""
        held = self._names(action)
        pressed = held - self._held
        for name in pressed:
            self._repeat_at[name] = now + self._config.repeat_delay
        for name in held & self._held & set(_DIRECTIONS):
            if now >= self._repeat_at[name]:
                pressed.add(name)
                self._repeat_at[name] = now + self._config.repeat_every
        self._held = held
        return pressed

    @staticmethod
    def _names(action: np.ndarray) -> set[str]:
        down = action[:NUM_BUTTONS] > BUTTON_PRESS_THRESHOLD
        names = {name for name, i in BUTTON_INDEX.items() if down[i]}
        x, y = action[J_LEFT]
        for name, value in zip(_DIRECTIONS, (-x, x, -y, y), strict=True):
            if value > BUTTON_PRESS_THRESHOLD:
                names.add(name)
        return names


@dataclass(frozen=True)
class Choice:
    """The result. ``snapshot`` is None if the player changed their mind."""

    snapshot: Snapshot | None
    reason: str | None = None


class RewindMenu:
    """Steps through recent snapshots, then through the reasons."""

    def __init__(
        self, snapshots: Sequence[Snapshot], frame_index: int, every: int, fps: int,
        config: RewindConfig,
    ) -> None:  # fmt: skip
        if not snapshots:
            raise ValueError("nothing to rewind to")
        self._snapshots = list(snapshots)
        self._reasons = config.reasons
        newest = max(frame_index - self._snapshots[-1].frame_index, 0)
        count = len(self._snapshots)
        self._ages = [(newest + (count - 1 - i) * every) / fps for i in range(count)]
        old_enough = [i for i, age in enumerate(self._ages) if age >= config.default_seconds]
        self._at = old_enough[-1] if old_enough else 0
        self._asking_why = False
        self._reason = 0

    @property
    def snapshot(self) -> Snapshot:
        """The moment being previewed."""
        return self._snapshots[self._at]

    @property
    def lines(self) -> list[str]:
        """Text to show over the preview."""
        if self._asking_why:
            names = [r.replace("_", " ") for r in self._reasons]
            shown = [f"{'>' if i == self._reason else ' '} {n}" for i, n in enumerate(names)]
            return ["What went wrong?", *shown, "Bottom button: choose   Right button: skip"]
        return [
            f"REWIND {self._ages[self._at]:.1f} s   Left/Right: move",
            "Bottom button: go here   Right button: cancel",
        ]

    def update(self, pressed: set[str]) -> Choice | None:
        """Handle presses. Returns the choice once it is made."""
        if self._asking_why:
            step = ("DPAD_DOWN" in pressed) - ("DPAD_UP" in pressed)
            self._reason = (self._reason + step) % len(self._reasons)
            if _CONFIRM in pressed:
                return Choice(self.snapshot, self._reasons[self._reason])
            return Choice(self.snapshot) if _BACK in pressed else None
        step = ("DPAD_RIGHT" in pressed) - ("DPAD_LEFT" in pressed)
        self._at = min(max(self._at + step, 0), len(self._snapshots) - 1)
        if _CONFIRM in pressed:
            if not self._reasons:
                return Choice(self.snapshot)
            self._asking_why = True
        elif _BACK in pressed:
            return Choice(None)
        return None
