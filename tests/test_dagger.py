import numpy as np
import pandas as pd
import pytest

from rvla.actions import ACTION_DIM, make_action
from rvla.config import load_config, load_curation_config, load_play_config
from rvla.dagger import CoachController, coaching_report
from rvla.episodes import Episode, bad_spans, find_segments
from rvla.events import EventType
from rvla.rewind import Presses, RewindMenu
from rvla.session import Decision, Snapshot, Source

PLAY = load_play_config()
NOTHING = make_action()
JUMP = make_action(["SOUTH"])
IDLE_LIMIT = PLAY.coach.handback_idle_frames


class Coach:
    """A CoachController with a scripted person and a model that always holds right."""

    def __init__(self):
        self.human = NOTHING
        self.events = []
        self.planned = make_action(["DPAD_RIGHT"])
        outer = self

        class Model:
            def decide(self, frame, i):
                return Decision(outer.planned, Source.MODEL, model_action=outer.planned)

            def reset(self):
                pass

        self.controller = CoachController(
            Model(), lambda: self.human.copy(), PLAY.pad, PLAY.coach, load_config().menu_buttons
        )
        self.controller.log = self.events.append
        self.frame = 0

    def play(self, human, frames=1):
        self.human = human
        for _ in range(frames):
            decision = self.controller.decide(None, self.frame)
            self.frame += 1
        return decision


def test_takeover_is_immediate_and_idling_hands_back():
    coach = Coach()
    assert coach.play(NOTHING).source is Source.MODEL
    taken = coach.play(JUMP)
    assert taken.source is Source.CORRECTION
    np.testing.assert_array_equal(taken.action, JUMP)
    np.testing.assert_array_equal(taken.model_action, coach.planned)  # what it would have done
    assert coach.play(NOTHING, IDLE_LIMIT - 1).source is Source.CORRECTION
    assert coach.play(NOTHING).source is Source.MODEL
    assert coach.events == [EventType.TAKEOVER_START, EventType.TAKEOVER_END]


def test_handback_button_works_while_buttons_are_held():
    coach = Coach()
    coach.play(NOTHING)
    coach.play(JUMP, 5)
    both = make_action(["SOUTH", PLAY.coach.handback_button])
    assert coach.play(both).source is Source.MODEL
    assert coach.play(JUMP, 10).source is Source.MODEL, "still holding is not a new takeover"
    coach.play(NOTHING)
    assert coach.play(JUMP).source is Source.CORRECTION
    assert coach.events[:2] == [EventType.TAKEOVER_START, EventType.HANDBACK]


def test_our_own_buttons_are_not_a_takeover():
    coach = Coach()
    coach.play(NOTHING)
    for name in ("START", "BACK", PLAY.pad.flag_button, PLAY.coach.handback_button):
        assert coach.play(make_action([name])).source is Source.MODEL


def test_after_a_rewind_the_person_keeps_control_until_they_have_acted():
    coach = Coach()
    coach.controller.take_over()
    assert coach.play(NOTHING, 10 * IDLE_LIMIT).source is Source.CORRECTION
    coach.play(JUMP)
    assert coach.play(NOTHING, IDLE_LIMIT).source is Source.MODEL


def snapshots(count):
    every = PLAY.rewind.snapshot_every
    return [Snapshot(0, i * every, b"%d" % i, np.zeros(0), {}) for i in range(count)]


def menu(count=40):
    last = (count - 1) * PLAY.rewind.snapshot_every
    return RewindMenu(snapshots(count), last + 5, PLAY.rewind.snapshot_every, 60, PLAY.rewind)


def test_rewind_menu_starts_at_the_default_and_steps_both_ways():
    m = menu()
    now = 39 * 15 + 5
    default = PLAY.rewind.default_seconds * 60
    assert default <= now - m.snapshot.frame_index < default + 15
    start = m.snapshot.frame_index
    m.update({"DPAD_LEFT"})
    assert m.snapshot.frame_index == start - 15
    for _ in range(100):
        m.update({"DPAD_RIGHT"})
    assert m.snapshot.frame_index == 39 * 15
    assert menu(2).snapshot.frame_index == 0, "a short episode goes back to its start"


def test_rewind_menu_choices():
    m = menu()
    assert m.update({"SOUTH"}) is None and "What went wrong?" in m.lines[0]
    m.update({"DPAD_DOWN"})
    choice = m.update({"SOUTH"})
    assert (choice.snapshot, choice.reason) == (m.snapshot, PLAY.rewind.reasons[1])
    skipped = menu()
    skipped.update({"SOUTH"})
    assert skipped.update({"EAST"}).reason is None
    assert menu().update({"EAST"}).snapshot is None


def test_presses_ignore_what_was_held_and_repeat_directions():
    left, config = make_action(j_left=(-1, 0)), PLAY.rewind
    presses = Presses(JUMP, config, now=0.0)
    assert presses.update(JUMP, 10.0) == set()
    assert presses.update(left, 10.0) == {"DPAD_LEFT"}
    assert presses.update(left, 10.0 + config.repeat_delay / 2) == set()
    assert presses.update(left, 10.0 + config.repeat_delay) == {"DPAD_LEFT"}
    assert presses.update(NOTHING, 11.0) == set()
    assert presses.update(JUMP, 11.1) == {"SOUTH"}
    assert presses.update(JUMP, 99.0) == set(), "only directions repeat"


def episode(index, source, parent=None, events=(), pressed=1) -> Episode:
    n = len(source)
    snes = np.zeros((n, 12), int)
    snes[:, 0] = pressed
    rows = pd.DataFrame({"source": source, "action_snes": list(snes), "ram.health": [16] * n})
    sidecar = {
        "start_state": "Start", "parent_episode": parent, "events": list(events),
        "reason": None if parent is None else "fell",
    }  # fmt: skip
    return Episode("rec", index, 60, sidecar, rows, "v.mp4", 0.0)


def rewind(to_episode, to_frame, at):
    data = {"to_episode": to_episode, "to_frame": to_frame}
    return [
        {"type": "bad_flag", "frame": at, "data": {}},
        {"type": "rewind", "frame": at, "data": data},
    ]


def test_bad_spans_follow_the_branches():
    M, C = int(Source.MODEL), int(Source.CORRECTION)
    tree = [
        episode(0, [M] * 600, events=rewind(0, 420, 600)),
        episode(1, [C] * 60 + [M] * 100, parent=0, events=rewind(0, 300, 160)),  # past its start
        episode(2, [C] * 90 + [M] * 200, parent=0, events=rewind(2, 240, 290)),
        episode(3, [C] * 50, parent=2),
    ]
    assert bad_spans(tree) == {0: (300, 600), 1: (0, 160), 2: (240, 290)}
    report = coaching_report(tree)
    assert (report["bad_flags"], report["takeovers"], report["reasons"]) == (3, 0, {"fell": 3})


def test_segments_for_takeovers_corrections_and_handbacks():
    M, C = int(Source.MODEL), int(Source.CORRECTION)
    curation = load_curation_config()
    pressed = np.ones(200, int)
    pressed[40:50] = 0  # let go for the last 10 frames of the correction
    child = episode(1, [C] * 50 + [M] * 50 + [C] * 100, parent=0, pressed=pressed)
    assert find_segments(child, curation, (150, 200)) == [
        ("correction", (0, 50)),
        ("handback", (40, 50)),
        ("takeover", (100, 200)),
        ("model_bad", (150, 200)),
    ]
    person = episode(0, [int(Source.HUMAN)] * 100)
    assert find_segments(person, curation, (50, 100)) == [("human_bad", (50, 100))]


@pytest.mark.rom
def test_full_coaching_session(tmp_path, monkeypatch):
    """Take over live, flag, rewind, correct and hand back, through the real window loop."""
    import gzip
    import json
    import subprocess
    import sys

    import stable_retro as retro

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    import pygame

    from rvla import env as env_module
    from rvla.actions import ActionMapper
    from rvla.config import REPO_ROOT
    from rvla.dagger import point_at
    from rvla.env import GameEnv
    from rvla.episodes import load_episodes
    from rvla.live import LiveLoop
    from rvla.recorder import EpisodeContext, Recorder
    from rvla.session import Session

    config = load_config()
    try:
        retro.data.get_romfile_path(config.game.id, retro.data.Integrations.ALL)
    except FileNotFoundError:
        pytest.skip("ROM not imported; run scripts/import_rom.py")

    class Person:
        pad_name = "fake"
        action = NOTHING

        def read(self):
            return self.action.copy()

        def handle_events(self, events):
            pass

    class Window:
        lines = ()

        def show(self, frame, lines=()):
            self.lines = list(lines)

    class Model:
        def decide(self, frame, i):
            plan = make_action(["DPAD_RIGHT"] + (["SOUTH"] if i % 40 < 20 else []))
            return Decision(plan, Source.MODEL, model_action=plan, chunk_step=i % 18)

        def reset(self):
            pass

    pygame.display.init()
    env = GameEnv(config)
    monkeypatch.setattr(env_module, "INTEGRATIONS_DIR", tmp_path / "states")
    person, window = Person(), Window()
    coach = CoachController(Model(), person.read, PLAY.pad, PLAY.coach, config.menu_buttons)
    record = PLAY.record.model_copy(update={"data_dir": tmp_path})
    recorder = Recorder(config, record, "coach", EpisodeContext("x.pt", 7))
    session = Session(env, ActionMapper(config), coach, PLAY.rewind, (recorder,))
    coach.log = session.log
    loop = LiveLoop(session, env, person, window, PLAY, 0.5, on_rewind=coach.take_over)

    def ticks(action, count=1):
        person.action = action
        for _ in range(count):
            loop.tick()

    flag = make_action([PLAY.pad.flag_button])
    left = make_action(["DPAD_LEFT"])
    ticks(NOTHING, 200)
    ticks(left, 60)  # live takeover
    ticks(NOTHING, IDLE_LIMIT + 100)  # idle handback, then the model plays on
    ticks(flag)
    frames = loop.frames
    assert window.lines[0].startswith("REWIND 3.")
    ticks(NOTHING, 5)
    ticks(left)  # one snapshot further back
    ticks(NOTHING)
    ticks(JUMP)
    ticks(NOTHING)
    ticks(JUMP)  # first reason
    assert loop.frames == frames, "the game stands still in the menu"
    ticks(JUMP, 30)
    assert loop.frames == frames, "and until the button is let go and pressed again"
    ticks(NOTHING, 2)
    ticks(left, 50)
    ticks(make_action([PLAY.coach.handback_button]))
    ticks(NOTHING, 60)
    session.end_episode()
    assert recorder.close() == 2
    env_frames = loop.frames
    loop.close()

    parent, child = load_episodes(recorder.root)
    assert len(parent) + len(child) == env_frames
    kinds = [e["type"] for e in parent.sidecar["events"]]
    assert kinds == ["takeover_start", "takeover_end", "bad_flag", "rewind"]
    assert [e["type"] for e in child.sidecar["events"]] == ["takeover_start", "handback"]
    assert child.sidecar["parent_episode"] == 0 and child.sidecar["reason"] == "hit_by_enemy"
    branch = child.sidecar["branch_frame"]
    assert bad_spans([parent, child]) == {0: (branch, len(parent))}
    assert 180 + 15 <= len(parent) - branch < 180 + 30
    sources = child.rows["source"].to_numpy()
    assert (sources[:50] == Source.CORRECTION).all() and (sources[50:] == Source.MODEL).all()
    assert not np.isnan(child.stack("model_action")[:50]).any(), "the model kept proposing"
    assert parent.stack("model_action").shape == (len(parent), ACTION_DIM)

    # The branch point is on disk, and is the state the correction started from.
    saved = next((tmp_path / "states").rglob(f"{child.sidecar['branch_state']}.state"))
    state = (recorder.root / "states" / "episode_000001.state").read_bytes()
    assert gzip.decompress(saved.read_bytes()) == gzip.decompress(state)
    env.close()
    env = GameEnv(config)  # as dagger.py does it, in an environment never used before
    point = point_at(env, parent, branch)
    assert point.ram["x"] == child.ram["x"][0]
    env.close()

    sidecars = json.loads((recorder.root / "sidecars" / "episode_000000.json").read_text())
    assert sidecars["dagger_round"] == 7
    script = str(REPO_ROOT / "scripts" / "verify_dataset.py")
    result = subprocess.run([sys.executable, script, str(recorder.root)], capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
