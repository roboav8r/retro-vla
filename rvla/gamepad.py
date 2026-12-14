"""Human input: gamepad (SDL GameController API) and keyboard, as 25-dim actions."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from typing import Any

# SDL maps Nintendo-style pads by LABEL by default, which swaps A/B and X/Y relative to the
# positional names we use. Must be set before SDL starts.
os.environ["SDL_GAMECONTROLLER_USE_BUTTON_LABELS"] = "0"

import numpy as np  # noqa: E402
import pygame  # noqa: E402
from pygame._sdl2 import controller as sdl_controller  # noqa: E402

from rvla.actions import (  # noqa: E402
    BUTTON_INDEX,
    BUTTON_PRESS_THRESHOLD,
    NUM_BUTTONS,
    make_action,
    split_action,
)
from rvla.config import PadConfig  # noqa: E402

AXIS_MAX = 32767

SDL_BUTTONS: dict[str, int] = {
    "SOUTH": pygame.CONTROLLER_BUTTON_A,
    "EAST": pygame.CONTROLLER_BUTTON_B,
    "WEST": pygame.CONTROLLER_BUTTON_X,
    "NORTH": pygame.CONTROLLER_BUTTON_Y,
    "BACK": pygame.CONTROLLER_BUTTON_BACK,
    "GUIDE": pygame.CONTROLLER_BUTTON_GUIDE,
    "START": pygame.CONTROLLER_BUTTON_START,
    "LEFT_THUMB": pygame.CONTROLLER_BUTTON_LEFTSTICK,
    "RIGHT_THUMB": pygame.CONTROLLER_BUTTON_RIGHTSTICK,
    "LEFT_SHOULDER": pygame.CONTROLLER_BUTTON_LEFTSHOULDER,
    "RIGHT_SHOULDER": pygame.CONTROLLER_BUTTON_RIGHTSHOULDER,
    "DPAD_UP": pygame.CONTROLLER_BUTTON_DPAD_UP,
    "DPAD_DOWN": pygame.CONTROLLER_BUTTON_DPAD_DOWN,
    "DPAD_LEFT": pygame.CONTROLLER_BUTTON_DPAD_LEFT,
    "DPAD_RIGHT": pygame.CONTROLLER_BUTTON_DPAD_RIGHT,
}


def apply_deadzone(x: float, y: float, deadzone: float) -> tuple[float, float]:
    """Radial deadzone, rescaled so output starts at 0 and still reaches 1."""
    radius = float(np.hypot(x, y))
    if radius <= deadzone:
        return 0.0, 0.0
    scale = min(1.0, (radius - deadzone) / (1 - deadzone)) / radius
    return x * scale, y * scale


def read_controller(pad: Any, deadzone: float) -> np.ndarray:
    """Read an SDL controller into a 25-dim action.

    SDL's stick Y is positive when pushed down, which is also NitroGen's convention.
    """

    def axis(index: int) -> float:
        return max(-1.0, pad.get_axis(index) / AXIS_MAX)

    action = make_action(
        [name for name, index in SDL_BUTTONS.items() if pad.get_button(index)],
        apply_deadzone(
            axis(pygame.CONTROLLER_AXIS_LEFTX), axis(pygame.CONTROLLER_AXIS_LEFTY), deadzone
        ),
        apply_deadzone(
            axis(pygame.CONTROLLER_AXIS_RIGHTX), axis(pygame.CONTROLLER_AXIS_RIGHTY), deadzone
        ),
    )
    action[BUTTON_INDEX["LEFT_TRIGGER"]] = axis(pygame.CONTROLLER_AXIS_TRIGGERLEFT)
    action[BUTTON_INDEX["RIGHT_TRIGGER"]] = axis(pygame.CONTROLLER_AXIS_TRIGGERRIGHT)
    return action


def read_keyboard(keys: Any, keymap: dict[int, str]) -> np.ndarray:
    """Read held keys into a 25-dim action."""
    return make_action([button for key, button in keymap.items() if keys[key]])


def is_flag_pressed(action: np.ndarray, config: PadConfig) -> bool:
    """Whether the "that was bad" button or its fallback chord is held."""

    def held(name: str) -> bool:
        return bool(action[BUTTON_INDEX[name]] > BUTTON_PRESS_THRESHOLD)

    chord = config.flag_chord
    return held(config.flag_button) or (bool(chord) and all(held(name) for name in chord))


def is_human_active(action: np.ndarray, config: PadConfig, ignore: Iterable[str] = ()) -> bool:
    """Whether input is strong enough to count as a takeover.

    The flag button does not count, nor do the buttons in ``ignore``.
    """
    buttons, j_left, j_right = split_action(action)
    pressed = buttons > BUTTON_PRESS_THRESHOLD
    for name in (config.flag_button, *ignore):
        pressed[BUTTON_INDEX[name]] = False
    sticks = max(np.hypot(*j_left), np.hypot(*j_right))
    return bool(pressed.any() or sticks > config.takeover_deadzone)


class HumanInput:
    """Merges the first connected gamepad with the keyboard. Handles hot-plugging."""

    def __init__(self, config: PadConfig, keyboard: dict[str, str]) -> None:
        self._config = config
        self._keymap = {pygame.key.key_code(key): button for key, button in keyboard.items()}
        self._pad: Any | None = None
        sdl_controller.init()
        self.refresh()

    @property
    def pad_name(self) -> str | None:
        return self._pad.name if self._pad is not None else None

    def refresh(self) -> None:
        """Pick up a newly connected pad, or drop one that has gone."""
        if self._pad is not None and not self._pad.attached():
            self._pad = None
        if self._pad is None:
            self._pad = first_controller()

    def handle_events(self, events: Sequence[pygame.event.Event]) -> None:
        """React to pads being connected or removed."""
        if any(e.type in (pygame.CONTROLLERDEVICEADDED, pygame.CONTROLLERDEVICEREMOVED)
               for e in events):  # fmt: skip
            self.refresh()

    def read(self) -> np.ndarray:
        """Current input. Call after pumping pygame events."""
        action = read_keyboard(pygame.key.get_pressed(), self._keymap)
        if self._pad is not None:
            pad = read_controller(self._pad, self._config.deadzone)
            action[:NUM_BUTTONS] = np.maximum(action[:NUM_BUTTONS], pad[:NUM_BUTTONS])
            action[NUM_BUTTONS:] = pad[NUM_BUTTONS:]
        return action


def first_controller() -> Any | None:
    """Open the first device SDL recognises as a game controller."""
    for i in range(sdl_controller.get_count()):
        if sdl_controller.is_controller(i):
            return sdl_controller.Controller(i)
    return None
