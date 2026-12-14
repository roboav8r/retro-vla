"""Uses FiftyOne's real database, with a temporary dataset and generated video."""

import fiftyone as fo
import numpy as np
import pandas as pd
import pytest

from rvla import fo_dataset
from rvla.actions import ACTION_DIM
from rvla.config import load_config, load_curation_config
from rvla.episodes import Episode
from rvla.splits import usable_episodes

N = 300


def make_episode(root, index, source, started_from) -> Episode:
    config = load_config()
    rows = {name: np.zeros(N, int) for name in ("source", "event", "chunk_step")}
    rows["source"][:] = source
    rows["intervention"], rows["reward"] = np.zeros(N, bool), np.zeros(N)
    rows["action"] = list(np.zeros((N, ACTION_DIM)))
    rows["model_action"] = list(np.full((N, ACTION_DIM), np.nan))
    rows["action_snes"] = list(np.ones((N, len(config.buttons)), int))
    for name in config.ram_vars:
        rows[f"ram.{name}"] = np.full(N, 5)
    rows["ram.health"][200:250] = 0  # one death
    sidecar = {
        "start_state": started_from, "events": [], "checkpoint": None, "dagger_round": None,
        "parent_episode": None, "branch_frame": None, "reason": None, "total_reward": 0.0,
    }  # fmt: skip
    return Episode(root, index, 60, sidecar, pd.DataFrame(rows), root / "video.mp4", 0.0)


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    import av

    with av.open(str(tmp_path / "video.mp4"), "w") as container:
        stream = container.add_stream("libx264", rate=60)
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        for i in range(N):
            image = np.full((64, 64, 3), i % 256, np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, "rgb24")))
        container.mux(stream.encode())
    monkeypatch.setattr(fo_dataset, "dataset_name", lambda _: "rvla-test")
    config, curation = load_config(), load_curation_config()
    data = fo_dataset.open_dataset(config, rebuild=True)
    for index, source in enumerate((0, 1)):
        episode = make_episode(tmp_path, index, source, "Start")
        fo_dataset._add_episode(data, tmp_path, episode, config, curation)
    yield data
    if fo.dataset_exists("rvla-test"):
        fo.delete_dataset("rvla-test")


def test_refreshing_and_deleting_views_keeps_the_dataset(dataset):
    """FiftyOne marks a dataset temporary if a deleted view mentions a "_state" field."""
    assert "model vs human" in fo_dataset.save_views(dataset)
    fo_dataset.save_views(dataset)
    dataset.delete_saved_views()
    dataset.reload()
    assert dataset.persistent
    assert len(dataset) == 2
    fields = [*dataset.get_field_schema(), *dataset.get_frame_field_schema()]
    assert not [f for f in fields if "_state" in f]


def test_split_uses_people_and_cuts_deaths(dataset):
    config, split = load_config(), load_curation_config().split
    (episode,) = usable_episodes(dataset, config, split)
    assert (episode.episode, episode.ranges) == (0, [(0, 80), (250, N)])
    sample = dataset.first()
    sample.tags.append("bad")
    sample.save()
    assert usable_episodes(dataset, config, split) == []


def test_coached_episodes_show_their_branches_and_only_corrections_are_trained_on(
    dataset, tmp_path
):
    config, curation = load_config(), load_curation_config()
    parent, child = (make_episode(tmp_path, i, 1, "Start") for i in (10, 11))
    for episode in (parent, child):
        episode.rows["ram.health"] = 16
    parent.sidecar["events"] = [{"type": "bad_flag", "frame": N, "data": {}}]
    child.rows.loc[:99, "source"] = 2
    child.sidecar.update(parent_episode=10, branch_frame=120, reason="fell", branch_state="fix-1")
    fo_dataset._add_episode(dataset, tmp_path, parent, config, curation, (120, N))
    fo_dataset._add_episode(dataset, tmp_path, child, config, curation)

    views = fo_dataset.save_views(dataset)
    assert {"corrections", "model bad", "reason fell"} <= set(views)
    assert fo_dataset.save_views(dataset) == views and dataset.persistent
    first = dataset.one(fo.ViewField("episode_index") == 10)
    second = dataset.one(fo.ViewField("episode_index") == 11)
    assert "has_bad_flag" in first.tags and "has_correction" in second.tags
    assert second.parent_key == first.episode_key
    assert [(d.label, d.support) for d in first.segments.detections] == [("model_bad", [121, N])]
    assert fo_dataset.failure_points(dataset, ["model_bad"])[0]["frame"] == 120

    chosen = {e.episode: e.ranges for e in usable_episodes(dataset, config, curation.split)}
    assert chosen[11] == [(0, 100)] and 10 not in chosen
    first.tags.append(curation.split.good_tag)
    first.save()
    chosen = {e.episode: e.ranges for e in usable_episodes(dataset, config, curation.split)}
    assert chosen[10] == [(0, 120)], "good model play is used, but not what was undone"
