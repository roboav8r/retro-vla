"""The single source of truth for action layouts and mappings.

Two layouts exist:

* the 25-dim NitroGen vector ``[buttons(21), j_left(2), j_right(2)]``. This is the
  order ``NitrogenTokenizer.pack_actions`` trains on (``NitroGen.pack_actions``, which
  puts sticks first, is never called). Buttons are 0/1 and sticks are in [-1, 1]; the
  tokenizer does its own rescaling of sticks to [0, 1].
* the emulator's button vector (12 bits on SNES), in the order given by the config.

Human and model actions go through the same ``ActionMapper``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Literal

import numpy as np

from rvla.config import GameConfig

# Pinned copy of nitrogen.shared.BUTTON_ACTION_TOKENS; a test compares the two.
NITROGEN_BUTTONS: tuple[str, ...] = (
    "BACK",
    "DPAD_DOWN",
    "DPAD_LEFT",
    "DPAD_RIGHT",
    "DPAD_UP",
    "EAST",
    "GUIDE",
    "LEFT_SHOULDER",
    "LEFT_THUMB",
    "LEFT_TRIGGER",
    "NORTH",
    "RIGHT_BOTTOM",
    "RIGHT_LEFT",
    "RIGHT_RIGHT",
    "RIGHT_SHOULDER",
    "RIGHT_THUMB",
    "RIGHT_TRIGGER",
    "RIGHT_UP",
    "SOUTH",
    "START",
    "WEST",
)
BUTTON_INDEX: dict[str, int] = {name: i for i, name in enumerate(NITROGEN_BUTTONS)}
NUM_BUTTONS = len(NITROGEN_BUTTONS)
ACTION_NAMES: tuple[str, ...] = (
    *NITROGEN_BUTTONS,
    "j_left_x",
    "j_left_y",
    "j_right_x",
    "j_right_y",
)
ACTION_DIM = len(ACTION_NAMES)
J_LEFT = slice(NUM_BUTTONS, NUM_BUTTONS + 2)
J_RIGHT = slice(NUM_BUTTONS + 2, NUM_BUTTONS + 4)

BUTTON_PRESS_THRESHOLD = 0.5  # same as NitroGen's play.py and tokenizer

_OPPOSITES = (("UP", "DOWN"), ("LEFT", "RIGHT"))
_DIRECTIONS = ("UP", "DOWN", "LEFT", "RIGHT")


def make_action(
    pressed: Iterable[str] = (),
    j_left: Sequence[float] = (0.0, 0.0),
    j_right: Sequence[float] = (0.0, 0.0),
) -> np.ndarray:
    """Build a 25-dim action from pressed button names and stick positions."""
    action = np.zeros(ACTION_DIM, dtype=np.float32)
    for name in pressed:
        action[BUTTON_INDEX[name]] = 1.0
    action[J_LEFT] = j_left
    action[J_RIGHT] = j_right
    return action


def join_action(buttons: np.ndarray, j_left: np.ndarray, j_right: np.ndarray) -> np.ndarray:
    """Pack separate arrays (any leading dims) into the 25-dim layout."""
    return np.concatenate([buttons, j_left, j_right], axis=-1).astype(np.float32)


def split_action(action: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(buttons, j_left, j_right)`` views of actions with any leading dims."""
    if action.shape[-1] != ACTION_DIM:
        raise ValueError(f"expected last dim {ACTION_DIM}, got shape {action.shape}")
    return action[..., :NUM_BUTTONS], action[..., J_LEFT], action[..., J_RIGHT]


class ActionMapper:
    """Maps 25-dim actions to emulator buttons and back, as set by the game config."""

    def __init__(self, config: GameConfig) -> None:
        self.emulator_buttons = tuple(config.buttons)
        self._emu_index = {name: i for i, name in enumerate(self.emulator_buttons)}
        self._threshold = config.stick.threshold
        self._up_sign = config.stick.up_sign

        unknown_pad = (set(config.button_map) | set(config.menu_buttons)) - set(BUTTON_INDEX)
        unknown_emu = set(config.button_map.values()) - set(self._emu_index)
        if unknown_pad or unknown_emu:
            raise ValueError(f"unknown buttons in config: {sorted(unknown_pad | unknown_emu)}")

        self._pairs = [
            (BUTTON_INDEX[pad], self._emu_index[emu]) for pad, emu in config.button_map.items()
        ]
        self._menu = [BUTTON_INDEX[name] for name in config.menu_buttons]

    def sanitize(self, action: np.ndarray, allow_menu: bool) -> np.ndarray:
        """Return the action that is really executed, which is also what gets recorded.

        Buttons become 0/1, sticks are clipped, GUIDE is cleared (it is reserved for our
        own controls), and menu buttons are cleared unless allowed.
        """
        if action.shape != (ACTION_DIM,):
            raise ValueError(f"expected shape ({ACTION_DIM},), got {action.shape}")
        if not np.isfinite(action).all():
            raise ValueError("action contains NaN or inf")
        out = np.clip(action, -1.0, 1.0).astype(np.float32)
        out[:NUM_BUTTONS] = action[:NUM_BUTTONS] > BUTTON_PRESS_THRESHOLD
        out[BUTTON_INDEX["GUIDE"]] = 0.0
        if not allow_menu:
            out[self._menu] = 0.0
        return out

    def to_emulator(self, action: np.ndarray) -> np.ndarray:
        """Map one 25-dim action to the emulator's button vector (uint8).

        Directions are D-pad OR left stick. Opposite directions cancel, since a real
        D-pad cannot press both and games can misbehave if it happens.
        """
        buttons, (x, y), _ = split_action(action)
        out = np.zeros(len(self.emulator_buttons), dtype=np.uint8)
        for pad, emu in self._pairs:
            if buttons[pad] > BUTTON_PRESS_THRESHOLD:
                out[emu] = 1

        up = y * self._up_sign
        for name, value in (("RIGHT", x), ("LEFT", -x), ("UP", up), ("DOWN", -up)):
            if value > self._threshold:
                out[self._emu_index[name]] = 1

        for a, b in _OPPOSITES:
            ia, ib = self._emu_index[a], self._emu_index[b]
            if out[ia] and out[ib]:
                out[ia] = out[ib] = 0
        return out

    def from_emulator(self, emulator_action: np.ndarray) -> np.ndarray:
        """Map an emulator button vector to a 25-dim action, using the D-pad for directions."""
        action = make_action()
        for pad, emu in self._pairs:
            action[pad] = float(emulator_action[emu] > 0)
        return action

    def training_targets(
        self, actions: np.ndarray, directions: Literal["stick", "dpad"]
    ) -> np.ndarray:
        """Recorded actions, shape ``(n, 25)``, in the one form the model should learn.

        People mix D-pad and stick, and the base model steers with the stick. Directions are
        written to one of them at full tilt, always meaning what the emulator received. Menu
        buttons and the unused right stick are cleared.
        """
        out = np.zeros_like(actions, dtype=np.float32)
        for i, action in enumerate(actions):
            clean = self.sanitize(action, allow_menu=False)
            emulator = self.to_emulator(clean)
            pressed = {d: float(emulator[self._emu_index[d]]) for d in _DIRECTIONS}
            out[i, :NUM_BUTTONS] = clean[:NUM_BUTTONS]
            for name, value in pressed.items():
                out[i, BUTTON_INDEX[f"DPAD_{name}"]] = value if directions == "dpad" else 0.0
            if directions == "stick":
                out[i, J_LEFT] = (
                    pressed["RIGHT"] - pressed["LEFT"],
                    (pressed["UP"] - pressed["DOWN"]) * self._up_sign,
                )
        return out
