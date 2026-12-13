import numpy as np
import pytest
import stable_retro as retro

from rvla.actions import ActionMapper, make_action
from rvla.config import load_config, load_play_config
from rvla.env import GameEnv
from rvla.events import EventType
from rvla.session import Decision, Session, Source

pytestmark = pytest.mark.rom


@pytest.fixture
def env():
    config = load_config()
    try:
        retro.data.get_romfile_path(config.game.id, retro.data.Integrations.ALL)
    except FileNotFoundError:
        pytest.skip("ROM not imported; run scripts/import_rom.py")
    env = GameEnv(config)
    yield env
    env.close()


def rollout(env, actions):
    return [env.step(a)[0].copy() for a in actions]


def test_reset_is_deterministic(env):
    actions = np.random.default_rng(0).integers(0, 2, (300, 12), dtype=np.uint8)
    env.reset()
    first = rollout(env, actions)
    env.reset()
    np.testing.assert_array_equal(first, rollout(env, actions))


def test_snapshot_restores_mid_episode(env):
    rng = np.random.default_rng(1)
    env.reset()
    rollout(env, rng.integers(0, 2, (120, 12), dtype=np.uint8))
    snapshot, ram = env.get_state(), env.read_ram_vars()
    actions = rng.integers(0, 2, (120, 12), dtype=np.uint8)
    first = rollout(env, actions)
    env.set_state(snapshot)
    assert env.read_ram_vars() == ram
    np.testing.assert_array_equal(first, rollout(env, actions))


class Scripted:
    """Plays the same seeded input for a given frame index."""

    resets = 0

    def decide(self, frame, frame_index):
        rng = np.random.default_rng(frame_index // 10)
        names = [b for b in ("DPAD_RIGHT", "SOUTH", "WEST") if rng.random() < 0.5]
        return Decision(make_action(names), Source.HUMAN)

    def reset(self):
        self.resets += 1


def test_session_rewind_replays_exactly(env):
    steps = []
    rewind = load_play_config().rewind
    controller = Scripted()
    session = Session(env, ActionMapper(env.config), controller, rewind, (steps.append,))
    for _ in range(200):
        session.step()
    target = session.snapshots[-5]
    session.rewind(target)
    assert session.frame_index == target.frame_index
    assert session.events[-1].type is EventType.REWIND
    assert session.events[-1].frame == 200
    assert controller.resets == 2
    for _ in range(200 - target.frame_index):
        session.step()
    original, replay = steps[target.frame_index : 200], steps[200:]
    assert len(original) == len(replay) > 0
    for a, b in zip(original, replay, strict=True):
        assert a.frame_index == b.frame_index and a.ram == b.ram
        np.testing.assert_array_equal(a.frame, b.frame)
    indices = [s.frame_index for s in session.snapshots]
    assert indices == sorted(set(indices))


def test_snapshot_buffer_is_bounded(env):
    rewind = load_play_config().rewind.model_copy(update={"buffer_seconds": 1.0})
    session = Session(env, ActionMapper(env.config), Scripted(), rewind)
    for _ in range(300):
        session.step()
    assert len(session.snapshots) == 5


def hold(env, frames, *buttons):
    mapper = ActionMapper(env.config)
    action = mapper.to_emulator(make_action(buttons))
    return [env.step(action)[3] for _ in range(frames)]


def test_progress_variables_track_movement(env):
    env.reset()
    hold(env, 30)
    right = hold(env, 420, "DPAD_RIGHT")
    xs = [r["x"] for r in right]
    assert all(0 <= b - a <= 3 for a, b in zip(xs, xs[1:], strict=False))
    assert xs[-1] - xs[0] > 400
    assert {r["section"] for r in right} == {0}
    assert all(r["camera_x"] == r["x"] - 128 for r in right[150:])
    assert right[-1]["time"] < right[0]["time"]

    left = hold(env, 60, "DPAD_LEFT")
    assert left[-1]["x"] < left[0]["x"] - 40
    ground = hold(env, 30)[-1]["y"]
    jump = [r["y"] for r in hold(env, 60, "SOUTH")]
    assert min(jump) < ground - 30 and jump[-1] == ground


def test_eval_states_match_their_labels(env):
    config = env.config
    assert len(config.eval_states) == 10
    for item in config.eval_states:
        _, ram = env.load_state(item.state)
        assert ram["section"] == item.section, item.state
        assert config.block_label(ram) in item.state
        assert ram["health"] == config.eval_normalize["health"]
        assert ram["boss_health"] == 16
