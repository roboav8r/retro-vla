import numpy as np
import pytest
import stable_retro as retro

from rvla.config import load_config
from rvla.env import GameEnv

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
