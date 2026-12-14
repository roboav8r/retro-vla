import numpy as np
import pytest
import stable_retro as retro

from rvla.actions import ActionMapper, make_action
from rvla.config import load_config, load_play_config
from rvla.env import INTEGRATIONS_DIR, GameEnv
from rvla.events import EventType
from rvla.session import Decision, Session, Source, load_start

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


class Log:
    """Collects what a session reports."""

    def __init__(self):
        self.episodes = []

    def on_start(self, info):
        self.episodes.append((info, [], []))

    def on_step(self, step):
        self.episodes[-1][1].append(step)

    def on_end(self, info, events):
        assert info is self.episodes[-1][0]
        self.episodes[-1][2].extend(events)


class Looping(Scripted):
    """Input that depends on time since ``offset``, to repeat a parent's actions in a branch."""

    offset = 0

    def decide(self, frame, frame_index):
        return super().decide(frame, frame_index + self.offset)


def test_rewind_branches_and_replays_exactly(env):
    log, controller = Log(), Looping()
    session = Session(env, ActionMapper(env.config), controller, load_play_config().rewind, (log,))
    for _ in range(200):
        session.step()
    target = session.snapshots[-5]
    session.log(EventType.BAD_FLAG)
    session.rewind(target, reason="fell")
    assert session.frame_index == 0
    controller.offset = target.frame_index
    for _ in range(200 - target.frame_index):
        session.step()
    further_back = session.snapshots[0]
    session.rewind(further_back)
    session.rewind(further_back)  # an episode with no steps must not use up a number
    session.step()
    session.end_episode()

    (first, steps, events), (child, replay, _), (second, _, _) = log.episodes
    assert [first.number, child.number, second.number] == [0, 1, 2]
    assert first.parent_episode is None
    assert (child.parent_episode, child.branch_frame, child.reason) == (
        0, target.frame_index, "fell",
    )  # fmt: skip
    assert (second.parent_episode, second.branch_frame) == (0, further_back.frame_index)
    assert [e.type for e in events] == [EventType.BAD_FLAG, EventType.REWIND]
    original = steps[target.frame_index :]
    assert len(original) == len(replay) > 0
    for a, b in zip(original, replay, strict=True):
        assert a.ram == b.ram
        np.testing.assert_array_equal(a.frame, b.frame)


def test_event_is_attached_to_the_next_step(env):
    log = Log()
    rewind = load_play_config().rewind
    session = Session(env, ActionMapper(env.config), Scripted(), rewind, (log,))
    session.step()
    session.log(EventType.SAVE_STATE)
    session.step()
    session.step()
    events = [s.event for s in log.episodes[0][1]]
    assert events == [EventType.NONE, EventType.SAVE_STATE, EventType.NONE]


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
    folder = INTEGRATIONS_DIR / config.game.id
    if not all((folder / f"{item.state}.state").exists() for item in config.eval_states):
        pytest.skip("eval states missing; run scripts/make_eval_states.py")
    for item in config.eval_states:
        _, ram = env.load_state(item.state)
        assert ram["section"] == item.section, item.state
        assert config.block_label(ram) in item.state
        assert ram["health"] == config.eval_normalize["health"]
        assert ram["boss_health"] == 16


def test_recording_reloads_and_replays(env, tmp_path):
    """Record two linked episodes, then run the same check as scripts/verify_dataset.py."""
    import json
    import subprocess
    import sys

    from rvla.config import REPO_ROOT
    from rvla.recorder import EpisodeContext, Recorder

    play = load_play_config()
    record = play.record.model_copy(update={"data_dir": tmp_path})
    recorder = Recorder(env.config, record, "test", EpisodeContext(dagger_round=3))
    session = Session(env, ActionMapper(env.config), Scripted(), play.rewind, (recorder,))
    for _ in range(150):
        session.step()
    session.log(EventType.BAD_FLAG)
    session.rewind(session.snapshots[-4], reason="fell")
    for _ in range(90):
        session.step()
    session.end_episode()
    assert recorder.close() == 2

    sidecar = json.loads((recorder.root / "sidecars" / "episode_000001.json").read_text())
    assert (sidecar["parent_episode"], sidecar["reason"], sidecar["length"]) == (0, "fell", 90)
    assert sidecar["dagger_round"] == 3 and sidecar["config_hash"] == env.config.hash
    events = (recorder.root / "events.jsonl").read_text().splitlines()
    assert [json.loads(e)["type"] for e in events] == ["bad_flag", "rewind"]

    script = str(REPO_ROOT / "scripts" / "verify_dataset.py")
    result = subprocess.run(
        [sys.executable, script, str(recorder.root)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "All 2 episodes replay exactly" in result.stdout


def test_sessions_can_start_from_any_point_and_return_to_it(env):
    point = load_start(env, "Start", {"health": 9})
    assert point.ram["health"] == 9
    session = Session(env, ActionMapper(env.config), Scripted(), load_play_config().rewind)
    session.start_from(point)
    first = [session.step().frame.copy() for _ in range(60)]
    session.reset()
    assert session.episode.start_state == "Start" and session.ram == point.ram
    np.testing.assert_array_equal(first, [session.step().frame.copy() for _ in range(60)])
