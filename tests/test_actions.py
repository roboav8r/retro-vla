import itertools

import numpy as np
import pytest

from rvla.actions import (
    ACTION_DIM,
    BUTTON_INDEX,
    NITROGEN_BUTTONS,
    NUM_BUTTONS,
    ActionMapper,
    join_action,
    make_action,
    split_action,
)
from rvla.config import load_config


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def mapper(config):
    return ActionMapper(config)


def pressed(mapper, vector):
    return {n for n, v in zip(mapper.emulator_buttons, vector, strict=True) if v}


def test_button_order_is_pinned_to_nitrogen():
    from nitrogen.shared import BUTTON_ACTION_TOKENS

    assert tuple(BUTTON_ACTION_TOKENS) == NITROGEN_BUTTONS
    assert len(NITROGEN_BUTTONS) == 21
    assert ACTION_DIM == 25


def test_layout_matches_what_the_tokenizer_trains_on():
    """Our layout must equal NitrogenTokenizer.encode's, apart from its stick rescaling."""
    from nitrogen.mm_tokenizers import NitrogenTokenizer, NitrogenTokenizerConfig

    horizon = 18
    tok = NitrogenTokenizer(
        NitrogenTokenizerConfig(training=True, action_horizon=horizon, max_sequence_length=256)
    )
    rng = np.random.default_rng(0)
    actions = join_action(
        rng.integers(0, 2, (horizon, 21)),
        rng.uniform(-1, 1, (horizon, 2)),
        rng.uniform(-1, 1, (horizon, 2)),
    )
    buttons, j_left, j_right = split_action(actions)
    encoded = tok.encode(
        {
            "frames": np.zeros((1, 3, 256, 256), dtype=np.float32),
            "dropped_frames": np.zeros(1, dtype=bool),
            "buttons": buttons[None],
            "j_left": j_left[None],
            "j_right": j_right[None],
        }
    )
    expected = actions.copy()
    expected[:, 21:] = (expected[:, 21:] + 1) / 2
    np.testing.assert_allclose(encoded["actions"], expected, atol=1e-6)


def test_emulator_button_order_is_pinned(config):
    assert config.buttons == [
        "B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R",
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("pad", "emu"),
    [
        ("SOUTH", "B"),
        ("EAST", "A"),
        ("WEST", "Y"),
        ("NORTH", "X"),
        ("LEFT_SHOULDER", "L"),
        ("RIGHT_SHOULDER", "R"),
        ("START", "START"),
        ("BACK", "SELECT"),
        ("DPAD_UP", "UP"),
        ("DPAD_DOWN", "DOWN"),
        ("DPAD_LEFT", "LEFT"),
        ("DPAD_RIGHT", "RIGHT"),
    ],
)
def test_positional_mapping(mapper, pad, emu):
    assert pressed(mapper, mapper.to_emulator(make_action([pad]))) == {emu}


def test_round_trip_all_valid_emulator_actions(mapper):
    names = mapper.emulator_buttons
    for bits in itertools.product((0, 1), repeat=len(names)):
        vec = np.array(bits, dtype=np.uint8)
        held = pressed(mapper, vec)
        if {"UP", "DOWN"} <= held or {"LEFT", "RIGHT"} <= held:
            continue
        np.testing.assert_array_equal(mapper.to_emulator(mapper.from_emulator(vec)), vec)


def test_stick_threshold(mapper, config):
    t = config.stick.threshold
    up = config.stick.up_sign
    assert pressed(mapper, mapper.to_emulator(make_action(j_left=(t, 0)))) == set()
    assert pressed(mapper, mapper.to_emulator(make_action(j_left=(t + 0.01, 0)))) == {"RIGHT"}
    assert pressed(mapper, mapper.to_emulator(make_action(j_left=(-t - 0.01, 0)))) == {"LEFT"}
    assert pressed(mapper, mapper.to_emulator(make_action(j_left=(0, up)))) == {"UP"}
    assert pressed(mapper, mapper.to_emulator(make_action(j_left=(0, -up)))) == {"DOWN"}


def test_right_stick_and_triggers_do_nothing(mapper):
    action = make_action(["LEFT_TRIGGER", "RIGHT_TRIGGER", "GUIDE"], j_right=(1, 1))
    assert not mapper.to_emulator(action).any()


def test_opposite_directions_cancel(mapper):
    assert not mapper.to_emulator(make_action(["DPAD_LEFT", "DPAD_RIGHT"])).any()
    action = make_action(["DPAD_LEFT", "SOUTH"], j_left=(1, 0))
    assert pressed(mapper, mapper.to_emulator(action)) == {"B"}


def test_sanitize_blocks_menu_and_guide(mapper):
    action = make_action(["START", "BACK", "GUIDE", "SOUTH"])
    blocked = mapper.sanitize(action, allow_menu=False)
    assert pressed(mapper, mapper.to_emulator(blocked)) == {"B"}
    allowed = mapper.sanitize(action, allow_menu=True)
    assert pressed(mapper, mapper.to_emulator(allowed)) == {"B", "START", "SELECT"}
    assert allowed[BUTTON_INDEX["GUIDE"]] == 0
    assert action[BUTTON_INDEX["START"]] == 1, "input must not be modified"


def test_sanitize_binarizes_clips_and_rejects_nan(mapper):
    action = make_action(j_left=(1.5, -2.0))
    action[BUTTON_INDEX["SOUTH"]] = 0.51
    action[BUTTON_INDEX["EAST"]] = 0.5
    out = mapper.sanitize(action, allow_menu=False)
    assert out[BUTTON_INDEX["SOUTH"]] == 1
    assert out[BUTTON_INDEX["EAST"]] == 0
    np.testing.assert_array_equal(split_action(out)[1], [1, -1])
    action[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        mapper.sanitize(action, allow_menu=False)


@pytest.mark.parametrize("directions", ["stick", "dpad"])
def test_training_targets_mean_the_same_to_the_emulator(mapper, directions):
    rng = np.random.default_rng(0)
    actions = rng.integers(0, 2, (200, ACTION_DIM)).astype(np.float32)
    actions[:, NUM_BUTTONS:] = rng.uniform(-1, 1, (200, 4))
    targets = mapper.training_targets(actions, directions)
    for action, target in zip(actions, targets, strict=True):
        executed = mapper.to_emulator(mapper.sanitize(action, allow_menu=False))
        np.testing.assert_array_equal(mapper.to_emulator(target), executed)
    dpad = targets[:, [BUTTON_INDEX[f"DPAD_{d}"] for d in ("UP", "DOWN", "LEFT", "RIGHT")]]
    stick = split_action(targets)[1]
    assert (stick if directions == "dpad" else dpad).max() == 0
    assert set(np.unique(stick if directions == "stick" else dpad)) <= {-1, 0, 1}
