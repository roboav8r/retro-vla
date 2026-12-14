"""Loads recordings into FiftyOne: one video sample per episode, with data on every frame.

The FiftyOne dataset is only a window on the recordings. Loading again adds new episodes and
leaves tags and edits on the old ones alone.

No field name may contain "_state": FiftyOne takes a saved view that mentions such a field for
one with a temporary dataset behind it, and deleting that view then deletes our whole dataset
(docs/FINDINGS.md).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import fiftyone as fo
import fiftyone.core.view as fov
import numpy as np
from fiftyone import ViewField as F

from rvla.actions import J_LEFT
from rvla.config import CurationConfig, GameConfig
from rvla.episodes import (
    Episode,
    Range,
    UnfinishedDatasetError,
    bad_spans,
    find_datasets,
    find_segments,
    load_episodes,
)
from rvla.events import EventType
from rvla.policy import InProcessBackend
from rvla.session import Source

CLIPS_DIR = "fo_clips"
IMAGES_DIR = "fo_images"
SEGMENTS = "segments"
FIX_TAG = "fix"  # put on segments in the App to coach the model there
_FRAMES_SUFFIX = "-frames"  # the companion image dataset for the Embeddings panel
_MAP_SIZE = 32  # stored size of the heatmaps; FiftyOne stretches them over the video


def dataset_name(config: GameConfig) -> str:
    return f"retro-vla-{config.game.id}"


def open_dataset(config: GameConfig, rebuild: bool = False) -> fo.Dataset:
    """Open the game's dataset, creating it if needed. ``rebuild`` discards tags and edits."""
    name = dataset_name(config)
    if rebuild:
        for old in (name, f"{name}{_FRAMES_SUFFIX}"):
            if fo.dataset_exists(old):
                fo.delete_dataset(old)
    if fo.dataset_exists(name):
        dataset = fo.load_dataset(name)
    else:
        dataset = fo.Dataset(name, persistent=True)
        dataset.media_type = "video"
        dataset.add_sample_field("episode_key", fo.StringField)
        dataset.create_index("episode_key", unique=True)
    # Declared because they can be empty, which leaves nothing to infer a type from.
    texts = ("checkpoint", "mode", "branch_reason", "parent_key", "branch_point")
    for field in texts:
        dataset.add_sample_field(field, fo.StringField)  # does nothing if it exists
    for field in ("dagger_round", "parent_episode", "branch_frame"):
        dataset.add_sample_field(field, fo.IntField)
    dataset.add_frame_field("event", fo.StringField)
    dataset.info["sensor_schema"] = sensor_schema(config)
    dataset.save()
    return dataset


def sensor_schema(config: GameConfig) -> dict[str, Any]:
    """What the gauge and trace panels of fo-video-sensor-data-sync should draw."""

    def channel(key: str, label: str, gauge: str, bounds: list[float | None], trace: bool) -> dict:
        return {
            "key": key,
            "label": label,
            "scope": "shared",
            "range": bounds,
            "gauge": gauge,
            "trace": trace,
        }

    meaning = {button: name.replace("_", " ") for name, button in config.controls.items()}
    menu = {config.button_map[b] for b in config.menu_buttons}
    channels = [
        channel(
            f"btn_{b}", f"{b} ({meaning[b]})" if b in meaning else b, "linear", [0, 1], b in meaning
        )
        for b in config.buttons
        if b not in menu
    ]
    channels += [channel(f"stick_{a}", f"Stick {a}", "signed", [-1, 1], False) for a in "xy"]
    channels += [
        channel(f"ram_{v}", v.replace("_", " ").capitalize(), "linear", [0, None], True)
        for v in config.ram_vars
        if v in ("health", "lives", "magic", "boss_health", "score")
    ]
    return {
        "version": 1,
        "frame_field": "frame_number",
        "frame_base": 1,
        "fps_field": "fps",
        "entities": [],
        "channels": channels,
    }


def add_recordings(
    dataset: fo.Dataset, data_dir: Path, config: GameConfig, curation: CurationConfig
) -> list[str]:
    """Add every episode that is not in the dataset yet. Returns their keys."""
    known = set(dataset.values("episode_key"))
    added = []
    for root in find_datasets(data_dir):
        try:
            episodes = load_episodes(root)
        except UnfinishedDatasetError as error:
            print(f"Skipped: {error}")
            continue
        bad = bad_spans(episodes)
        for episode in episodes:
            if episode.sidecar["game"] != config.game.id or episode.key in known:
                continue
            print(f"Adding {episode.key} ({len(episode) / episode.fps:.0f} s)")
            _add_episode(dataset, data_dir, episode, config, curation, bad.get(episode.index))
            added.append(episode.key)
    return added


def _add_episode(
    dataset: fo.Dataset,
    data_dir: Path,
    episode: Episode,
    config: GameConfig,
    curation: CurationConfig,
    bad: Range | None = None,
) -> None:
    clip = data_dir / CLIPS_DIR / f"{episode.key}.mp4"
    if not clip.exists():
        write_clip(episode, clip, curation.clip_scale)
    sidecar, metrics = episode.sidecar, episode.metrics(config)
    policy = sidecar.get("policy") or {}
    checkpoint = sidecar["checkpoint"]
    segments = [
        fo.TemporalDetection(label=label, support=[start + 1, end])
        for label, (start, end) in find_segments(episode, curation, bad)
    ]
    parent = sidecar["parent_episode"]
    sample = fo.Sample(
        filepath=str(clip),
        tags=_tags(episode),
        episode_key=episode.key,
        cap_id=episode.key,  # switches on the gauge panels
        recording=episode.root.name,
        episode_index=episode.index,
        fps=episode.fps,
        num_frames=len(episode),
        duration_s=len(episode) / episode.fps,
        source=episode.source,
        checkpoint=Path(checkpoint).name if checkpoint else None,
        mode=policy.get("mode"),
        dagger_round=sidecar["dagger_round"],
        started_from=sidecar["start_state"],
        parent_episode=sidecar["parent_episode"],
        branch_frame=sidecar["branch_frame"],
        parent_key=None if parent is None else f"{episode.root.name}/{parent:06d}",
        branch_reason=sidecar["reason"],
        branch_point=sidecar.get("branch_state"),
        total_reward=sidecar["total_reward"],
        score_gain=metrics.score_gain,
        max_block=metrics.block,
        max_section=metrics.max_section,
        max_position=metrics.max_position,
        deaths=metrics.deaths,
        damage=metrics.damage,
        segments=fo.TemporalDetections(detections=segments),
    )
    sample.compute_metadata()
    dataset.add_sample(sample)
    view = dataset.select(sample.id)
    view.ensure_frames()
    try:
        for name, values in _frame_fields(episode, config).items():
            view.set_values(f"frames.{name}", [values])
    except BaseException:
        dataset.delete_samples([sample.id])  # never leave a half-loaded episode behind
        raise


def _tags(episode: Episode) -> list[str]:
    """Where to look first. ``bad`` also keeps the episode out of training."""
    events = {e["type"] for e in episode.sidecar["events"]}
    marks = {
        "bad": episode.is_marked_bad,
        "has_bad_flag": "bad_flag" in events,
        "has_correction": episode.source == "correction",
    }
    return [tag for tag, on in marks.items() if on]


def _frame_fields(episode: Episode, config: GameConfig) -> dict[str, list[Any]]:
    """Per-frame values by field name, in frame order."""
    rows = episode.rows
    actions, pressed = episode.stack("action"), episode.stack("action_snes")
    stick = actions[:, J_LEFT].astype(float)
    fields: dict[str, list[Any]] = {
        "action": actions.astype(float).tolist(),
        "source": [Source(int(s)).name.lower() for s in rows["source"]],
        "intervention": rows["intervention"].astype(bool).tolist(),
        "event": [None if e == 0 else EventType(int(e)).name.lower() for e in rows["event"]],
        "chunk_step": rows["chunk_step"].astype(int).tolist(),
        "reward": rows["reward"].astype(float).tolist(),
        "stick_x": stick[:, 0].tolist(),
        "stick_y": stick[:, 1].tolist(),
        "block": [config.progress.blocks.get(s, "?") for s in _ram(episode, config)],
    }
    planned = episode.stack("model_action").astype(float)
    if not np.isnan(planned).all():
        missing = np.isnan(planned).any(axis=1)
        fields["model_action"] = [
            None if gone else values.tolist() for gone, values in zip(missing, planned, strict=True)
        ]
    for i, button in enumerate(config.buttons):
        fields[f"btn_{button}"] = pressed[:, i].astype(int).tolist()
    for name, values in episode.ram.items():
        fields[f"ram_{name}"] = values.astype(int).tolist()
    return fields


def _ram(episode: Episode, config: GameConfig) -> list[int]:
    return episode.ram[config.progress.section_var].tolist()


def write_clip(episode: Episode, path: Path, scale: int) -> None:
    """Cut one episode out of the packed video, as an upscaled copy any browser can play."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.mp4")
    # Aim half a frame early so rounding cannot skip the first frame.
    start = max(episode.video_start - 0.5 / episode.fps, 0)
    command = [
        _ffmpeg(), "-y", "-loglevel", "error", "-threads", str(max((os.cpu_count() or 2) // 4, 1)),
        "-ss", f"{start:.6f}", "-i", str(episode.video_path), "-frames:v", str(len(episode)),
        "-vf", f"scale=iw*{scale}:ih*{scale}:flags=neighbor,format=yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-g", "30",
        "-threads", str(max((os.cpu_count() or 2) // 4, 1)),
        "-movflags", "+faststart", "-an", str(partial),
    ]  # fmt: skip
    subprocess.run(command, check=True)
    count = _frame_count(partial)
    if count != len(episode):
        partial.unlink()
        raise RuntimeError(f"{episode.key}: clip has {count} frames, expected {len(episode)}")
    partial.rename(path)


def _ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        raise RuntimeError("ffmpeg not found; activate the retro-vla env")
    return path


def _frame_count(path: Path) -> int:
    import av

    with av.open(str(path)) as container:
        return container.streams.video[0].frames


def save_views(dataset: fo.Dataset) -> list[str]:
    """Create or refresh the saved views."""
    clips = {
        "deaths": ("death", "Each death, from shortly before it"),
        "damage": ("damage", "The half second around each hit"),
        "idle": ("idle", "Stretches with nothing pressed"),
        "takeovers": ("takeover", "Where a person took over from the model live"),
        "corrections": ("correction", "Moments replayed by a person after a rewind"),
        "model bad": ("model_bad", "What the model did that was undone by a rewind"),
    }
    present = set(dataset.distinct(f"{SEGMENTS}.detections.label"))
    views: dict[str, tuple[fov.DatasetView, str]] = {}
    for name, (label, description) in clips.items():
        if label in present:
            view = dataset.filter_labels(SEGMENTS, F("label") == label).to_clips(SEGMENTS)
            views[name] = (view, description)
    views["marked bad"] = (dataset.match_tags("bad"), "Episodes marked bad while playing")
    for reason in dataset.distinct("branch_reason"):
        if reason is not None:
            views[f"reason {reason.replace('_', ' ')}"] = (
                dataset.match(F("branch_reason") == reason),
                f"Corrections after a rewind for: {reason}",
            )
    states: dict[str, set[str]] = {}
    for state, source in zip(*dataset.values(["started_from", "source"]), strict=True):
        states.setdefault(state, set()).add(source)
    shared = [state for state, sources in states.items() if {"human", "model"} <= sources]
    if shared:
        views["model vs human"] = (
            dataset.match(F("started_from").is_in(shared)).sort_by("started_from"),
            "Episodes from start states that both have played, side by side",
        )
    for name, (view, description) in views.items():
        if dataset.has_saved_view(name):
            dataset.delete_saved_view(name)
        dataset.save_view(name, view, description=description)
    dataset.reload()
    if not dataset.persistent:
        dataset.persistent = True
        raise RuntimeError("FiftyOne marked the dataset as temporary; see docs/FINDINGS.md")
    return list(views)


def arrange_app(dataset: fo.Dataset) -> None:
    """Set colors, show focus maps by default, and fold away the less useful fields."""
    episode = [
        "episode_key", "source", "started_from", "duration_s", "max_block", "deaths", "damage",
        "score_gain", "checkpoint", "mode", "dagger_round", "branch_reason", "parent_key",
    ]  # fmt: skip
    labels = [SEGMENTS]
    frame_labels = [
        f"frames.{name}" for name in ("focus", "attention") if dataset.has_frame_field(name)
    ]
    groups = [
        fo.SidebarGroupDocument(name="tags"),
        fo.SidebarGroupDocument(name="episode", paths=episode),
        fo.SidebarGroupDocument(name="labels", paths=labels),
        fo.SidebarGroupDocument(name="frame labels", paths=frame_labels),
    ]
    dataset.app_config.sidebar_groups = groups
    shown = set(episode + labels + frame_labels)
    for group in (defaults := fo.DatasetAppConfig.default_sidebar_groups(dataset)):
        group.paths = [p for p in group.paths if p not in shown]
        group.expanded = False
    groups += [g for g in defaults if g.name not in ("tags", "labels", "frame labels") and g.paths]
    dataset.app_config.sidebar_groups = groups
    active = labels + [p for p in frame_labels if p == "frames.focus"]
    dataset.app_config.active_fields = fo.ActiveFields(paths=active)
    # One color per heatmap, fading out with its value, keeps the game visible underneath.
    dataset.app_config.color_scheme = fo.ColorScheme(
        color_by="field",
        opacity=0.6,
        fields=[
            {"path": "frames.focus", "fieldColor": "#ff6d04"},
            {"path": "frames.attention", "fieldColor": "#00b8ff"},
        ],
    )
    dataset.save()


def failure_points(
    dataset: fo.Dataset, labels: list[str], recording: str | None = None
) -> list[dict[str, Any]]:
    """Moments to coach: segments tagged ``fix``, or if ``labels`` are given, those segments.

    Only looks at what the model played. ``recording`` limits it to names starting like that.
    """
    points = []
    for sample in dataset.match(F("source") != "human").sort_by("episode_key"):
        if recording and not sample.recording.startswith(recording):
            continue
        for segment in sample.segments.detections if sample.segments else []:
            if segment.label in labels if labels else FIX_TAG in segment.tags:
                points.append(
                    {
                        "recording": sample.recording,
                        "episode": sample.episode_index,
                        "frame": segment.support[0] - 1,
                        "label": segment.label,
                    }
                )
    return points


def read_frames(episode: Episode, indices: list[int]) -> dict[int, np.ndarray]:
    """Decode some frames of an episode from the original recording."""
    import av

    wanted, found = set(indices), {}
    first = round(episode.video_start * episode.fps)
    with av.open(str(episode.video_path)) as container:
        stream = container.streams.video[0]
        container.seek(int(episode.video_start / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            index = round(float(frame.pts * stream.time_base) * episode.fps) - first
            if index in wanted:
                found[index] = frame.to_ndarray(format="rgb24")
            if len(found) == len(wanted):
                break
    if len(found) != len(wanted):
        raise RuntimeError(f"{episode.key}: could not read every frame asked for")
    return found


def _episodes_by_key(data_dir: Path, keys: list[str]) -> list[Episode]:
    roots = {key.split("/")[0] for key in keys}
    return [e for r in sorted(roots) for e in load_episodes(data_dir / r) if e.key in set(keys)]


def _heatmap(values: np.ndarray) -> fo.Heatmap:
    scaled = values / max(float(values.max()), 1e-9)
    smooth = cv2.resize(scaled.astype(np.float32), (_MAP_SIZE,) * 2, interpolation=cv2.INTER_CUBIC)
    return fo.Heatmap(map=(np.clip(smooth, 0, 1) * 255).astype(np.uint8), range=[0, 255])


def add_maps(
    dataset: fo.Dataset,
    data_dir: Path,
    keys: list[str],
    backend: InProcessBackend,
    curation: CurationConfig,
) -> None:
    """Add ``focus`` and ``attention`` heatmaps to every frame of some episodes.

    ``focus`` is how much hiding a part of the image changes the model's plan. Each map is
    scaled to its own maximum; ``focus_strength`` keeps the size of that maximum.
    """
    from rvla.attention import attention_map, occlusion_map

    for episode in _episodes_by_key(data_dir, keys):
        indices = list(range(0, len(episode), curation.map_every))
        print(f"Mapping {episode.key}: {len(indices)} frames")
        frames = read_frames(episode, indices)
        focus, attention, strength = [], [], []
        for i in indices:
            image = backend.prepare(frames[i])
            hidden = occlusion_map(backend, image)
            repeat = min(curation.map_every, len(episode) - i)
            focus += [_heatmap(hidden) for _ in range(repeat)]
            attention += [_heatmap(attention_map(backend, image)) for _ in range(repeat)]
            strength += [float(hidden.max())] * repeat
        view = dataset.match(F("episode_key") == episode.key)
        view.set_values("frames.focus", [focus])
        view.set_values("frames.attention", [attention])
        view.set_values("frames.focus_strength", [strength])


def add_embeddings(
    dataset: fo.Dataset, data_dir: Path, backend: InProcessBackend, curation: CurationConfig
) -> fo.Dataset:
    """Build the companion image dataset for the Embeddings panel from frames of every episode."""
    import fiftyone.brain as fob

    from rvla.attention import frame_embedding

    name = f"{dataset.name}{_FRAMES_SUFFIX}"
    images = fo.load_dataset(name) if fo.dataset_exists(name) else fo.Dataset(name, persistent=True)
    done = set(images.distinct("episode_key")) if images.has_sample_field("episode_key") else set()
    keys = [k for k in dataset.values("episode_key") if k not in done]
    for episode in _episodes_by_key(data_dir, keys):
        indices = list(range(0, len(episode), curation.embedding_every))
        frames = read_frames(episode, indices)
        parent = dataset.one(F("episode_key") == episode.key)
        samples = []
        for i in indices:
            path = data_dir / IMAGES_DIR / episode.key / f"{i + 1:06d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), frames[i][..., ::-1])
            data = parent.frames[i + 1]
            samples.append(
                fo.Sample(
                    filepath=str(path),
                    episode_key=episode.key,
                    frame_number=i + 1,
                    source=data["source"],
                    block=data["block"],
                    health=data["ram_health"] if data.has_field("ram_health") else None,
                    started_from=parent.started_from,
                    embedding=frame_embedding(backend, backend.prepare(frames[i])),
                )
            )
        images.add_samples(samples, progress=False)
    if images.has_brain_run("frames_umap"):
        images.delete_brain_run("frames_umap")
    neighbors = min(15, max(len(images) - 1, 2))
    fob.compute_visualization(
        images, embeddings="embedding", brain_key="frames_umap", seed=51,
        n_neighbors=neighbors, num_dims=2,
    )  # fmt: skip
    return images
