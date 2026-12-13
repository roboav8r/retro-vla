from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rvla.config import load_config, load_curation_config
from rvla.episodes import (
    Episode,
    UnfinishedDatasetError,
    find_segments,
    load_episodes,
    runs,
    subtract,
)
from rvla.splits import SplitEpisode, split_episodes

FPS = 60


def episode(health, pressed, source=None) -> Episode:
    n = len(health)
    buttons = np.zeros((n, 12), int)
    buttons[:, 0] = pressed
    rows = pd.DataFrame(
        {
            "ram.health": health,
            "action_snes": list(buttons),
            "source": source if source is not None else np.zeros(n, int),
        }
    )
    sidecar = {"start_state": "Start", "events": []}
    return Episode(Path("rec"), 0, FPS, sidecar, rows, Path("v.mp4"), 0.0)


def test_runs_and_subtract():
    assert runs(np.array([1, 1, 0, 1, 0, 0, 1, 1, 1]), 2) == [(0, 2), (6, 9)]
    assert subtract(100, [(0, 10), (40, 50), (55, 200)], 8) == [(10, 40)]


def test_segments_cover_death_damage_idle_and_takeover():
    curation = load_curation_config()
    n = 1000
    health = np.full(n, 16)
    health[300:] = 10
    health[500:650] = 0
    health[650:] = 16
    pressed = np.ones(n, int)
    pressed[700:900] = 0
    source = np.ones(n, int)
    source[950:] = 2
    found = find_segments(episode(health, pressed, source), curation)
    lead = round(curation.death_lead_seconds * FPS)
    assert found == [
        ("damage", (270, 330)),
        ("death", (500 - lead, 650)),
        ("idle", (700, 900)),
        ("intervention", (950, n)),
    ]


def test_zero_health_at_the_start_is_not_a_death():
    health = np.r_[np.zeros(200, int), np.full(100, 16)]
    found = find_segments(episode(health, np.ones(300, int)), load_curation_config())
    assert "death" not in [label for label, _ in found]


def test_unfinished_recording_is_reported(tmp_path):
    (tmp_path / "meta" / "episodes").mkdir(parents=True)
    (tmp_path / "meta" / "info.json").write_text("{}")
    (tmp_path / "meta" / "episodes" / "a.parquet").write_bytes(b"PAR1 cut off")
    with pytest.raises(UnfinishedDatasetError):
        load_episodes(tmp_path)


def part(recording, index, state, frames, lineage=None) -> SplitEpisode:
    return SplitEpisode(
        recording, index, state, index if lineage is None else lineage, [(0, frames)]
    )


def test_split_holds_out_whole_start_states():
    settings = load_curation_config().split
    episodes = [part("r", i, f"state{i % 10}", 1000) for i in range(40)]
    train, val, rule = split_episodes(episodes, settings)
    assert rule == "start state"
    assert len(train) + len(val) == 40 and 4 <= len(val) <= 8
    assert not {e.start_state for e in train} & {e.start_state for e in val}


def test_split_falls_back_to_episodes_and_keeps_rewinds_together():
    settings = load_curation_config().split
    episodes = [part("r", i, "Start", 1000, lineage=i - i % 2) for i in range(20)]
    train, val, rule = split_episodes(episodes, settings)
    assert rule == "episode" and val
    assert not {e.lineage for e in train} & {e.lineage for e in val}


def test_validation_recordings_win_over_holding_out():
    settings = load_curation_config().split
    episodes = [part("human-1", i, f"state{i}", 1000) for i in range(10)]
    episodes += [part("val-1", 0, "Start", 500)]
    train, val, rule = split_episodes(episodes, settings)
    assert rule == "recording name"
    assert [e.recording for e in val] == ["val-1"] and len(train) == 10


def test_single_episode_is_all_training():
    train, val, _ = split_episodes([part("r", 0, "Start", 5000)], load_curation_config().split)
    assert len(train) == 1 and not val


def test_eval_states_are_in_the_config():
    assert all(e.state.startswith("eval-") for e in load_config().eval_states)
