import numpy as np
import pygame
import pytest

from rvla.actions import BUTTON_INDEX, NITROGEN_BUTTONS, ActionMapper, make_action, split_action
from rvla.config import load_config, load_play_config
from rvla.gamepad import apply_deadzone, is_flag_pressed, is_human_active, read_controller


class FakePad:
    def __init__(self, buttons=(), axes=None):
        self._buttons, self._axes = set(buttons), axes or {}

    def get_button(self, i):
        return i in self._buttons

    def get_axis(self, i):
        return self._axes.get(i, 0)


@pytest.fixture(scope="module")
def play():
    return load_play_config()


def test_configured_names_are_valid(play):
    names = {play.pad.flag_button, *play.pad.flag_chord, *play.keyboard.values()}
    assert names <= set(NITROGEN_BUTTONS)


def test_buttons_triggers_and_sticks():
    pad = FakePad(
        {pygame.CONTROLLER_BUTTON_A, pygame.CONTROLLER_BUTTON_DPAD_UP},
        {pygame.CONTROLLER_AXIS_LEFTX: -32768, pygame.CONTROLLER_AXIS_TRIGGERRIGHT: 32767},
    )
    action = read_controller(pad, 0.15)
    buttons, j_left, j_right = split_action(action)
    assert {n for n, v in zip(NITROGEN_BUTTONS, buttons, strict=True) if v} == {
        "SOUTH", "DPAD_UP", "RIGHT_TRIGGER",
    }  # fmt: skip
    np.testing.assert_allclose(j_left, [-1, 0])
    np.testing.assert_allclose(j_right, [0, 0])


def test_stick_pushed_up_presses_up_in_game():
    pad = FakePad(axes={pygame.CONTROLLER_AXIS_LEFTY: -32768})
    mapper = ActionMapper(load_config())
    out = mapper.to_emulator(read_controller(pad, 0.15))
    assert [n for n, v in zip(mapper.emulator_buttons, out, strict=True) if v] == ["UP"]


def test_deadzone():
    assert apply_deadzone(0.1, 0.1, 0.15) == (0, 0)
    assert apply_deadzone(1, 0, 0.15) == pytest.approx((1, 0))
    assert 0 < apply_deadzone(0.16, 0, 0.15)[0] < 0.02


def test_flag_button_and_chord(play):
    assert is_flag_pressed(make_action(["GUIDE"]), play.pad)
    assert is_flag_pressed(make_action(["BACK", "START"]), play.pad)
    assert not is_flag_pressed(make_action(["START"]), play.pad)


def test_takeover_detection(play):
    assert is_human_active(make_action(["SOUTH"]), play.pad)
    assert is_human_active(make_action(j_left=(0.3, 0.3)), play.pad)
    assert not is_human_active(make_action(j_left=(0.2, 0)), play.pad)
    flag = make_action(["GUIDE"])
    assert not is_human_active(flag, play.pad)
    assert flag[BUTTON_INDEX["GUIDE"]] == 1, "input must not be modified"
