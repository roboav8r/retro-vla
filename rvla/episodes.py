"""Reads recorded episodes back, and finds the notable stretches in them.

Needs neither FiftyOne nor LeRobot, so training and tests can use it on its own.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rvla.config import CurationConfig, GameConfig
from rvla.metrics import EpisodeMetrics
from rvla.recorder import IMAGE_KEY, RAM_PREFIX
from rvla.session import Source

Range = tuple[int, int]  # frame indices, end not included


class UnfinishedDatasetError(RuntimeError):
    """The recording is still in progress, or was cut off before it could be closed."""


@dataclass(frozen=True)
class Episode:
    """One recorded episode. ``rows`` has one line per frame, in order."""

    root: Path
    index: int
    fps: int
    sidecar: dict[str, Any]
    rows: pd.DataFrame
    video_path: Path
    video_start: float  # seconds into the packed video

    @property
    def key(self) -> str:
        """Unique name, e.g. ``human-20261212-210105/000001``."""
        return f"{self.root.name}/{self.index:06d}"

    def __len__(self) -> int:
        return len(self.rows)

    def stack(self, column: str) -> np.ndarray:
        """A vector column such as ``action`` as a 2D array."""
        return np.stack(self.rows[column].to_list())

    @cached_property
    def ram(self) -> dict[str, np.ndarray]:
        """RAM variables by name."""
        return {
            name.removeprefix(RAM_PREFIX): self.rows[name].to_numpy()
            for name in self.rows.columns
            if name.startswith(RAM_PREFIX)
        }

    @property
    def source(self) -> str:
        """Who played: human, model, or correction if a person took over at any point."""
        present = {Source(int(s)) for s in self.rows["source"].unique()}
        if Source.CORRECTION in present or len(present) > 1:
            return "correction"
        return present.pop().name.lower()

    @property
    def is_marked_bad(self) -> bool:
        return any(e["type"] == "mark_bad_episode" for e in self.sidecar["events"])

    def metrics(self, config: GameConfig) -> EpisodeMetrics:
        """Score the episode the same way live runs are scored."""
        result = EpisodeMetrics(self.index, self.sidecar["start_state"])
        names = list(self.ram)
        last = None
        for values in zip(*(self.ram[n].tolist() for n in names), strict=True):
            now = dict(zip(names, values, strict=True))
            result.update(config, now, last)
            last = now
        return result


def find_datasets(data_dir: Path) -> list[Path]:
    """Every recording in a folder, oldest first."""
    return sorted(
        (p.parent.parent for p in data_dir.glob("*/meta/info.json")),
        key=lambda root: root.stat().st_ctime,
    )


def load_episodes(root: Path) -> list[Episode]:
    """Load all episodes of one recording."""
    info = json.loads((root / "meta" / "info.json").read_text())
    try:
        meta = _read_parquets(root / "meta" / "episodes")
        rows = _read_parquets(root / "data")
    except (ValueError, OSError) as error:  # Parquet files have no footer until closed
        raise UnfinishedDatasetError(f"{root.name} is not finished") from error
    video = f"videos/{IMAGE_KEY}"
    episodes = []
    for record in meta.sort_values("episode_index").to_dict("records"):
        index = int(record["episode_index"])
        path = info["video_path"].format(
            video_key=IMAGE_KEY,
            chunk_index=int(record[f"{video}/chunk_index"]),
            file_index=int(record[f"{video}/file_index"]),
        )
        own = rows[rows["episode_index"] == index].sort_values("frame_index")
        sidecar = json.loads((root / "sidecars" / f"episode_{index:06d}.json").read_text())
        if len(own) != sidecar["length"]:
            raise ValueError(
                f"{root.name} episode {index}: {len(own)} rows, expected {sidecar['length']}"
            )
        episodes.append(
            Episode(
                root=root,
                index=index,
                fps=int(info["fps"]),
                sidecar=sidecar,
                rows=own.reset_index(drop=True),
                video_path=root / path,
                video_start=float(record[f"{video}/from_timestamp"]),
            )
        )
    return episodes


def _read_parquets(folder: Path) -> pd.DataFrame:
    files = sorted(folder.rglob("*.parquet"))
    if not files:
        raise ValueError(f"no data in {folder}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def runs(mask: np.ndarray, min_length: int = 1) -> list[Range]:
    """Stretches where a boolean array is true."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], mask.astype(bool), [False]])))
    pairs = zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True)
    return [(a, b) for a, b in pairs if b - a >= min_length]


def bad_spans(episodes: list[Episode]) -> dict[int, Range]:
    """What was undone by rewinding, per episode of one recording.

    That is everything from the moment rewound to up to the flag. If it lies in an earlier
    episode, the episodes in between were undone completely.
    """
    by_index = {e.index: e for e in episodes}
    spans: dict[int, Range] = {}
    for episode in episodes:
        for event in episode.sidecar["events"]:
            if event["type"] != "rewind":
                continue
            current = episode
            while current.index != event["data"]["to_episode"]:
                spans[current.index] = (0, len(current))
                current = by_index[current.sidecar["parent_episode"]]
            start = min(event["data"]["to_frame"], spans.get(current.index, (len(current), 0))[0])
            spans[current.index] = (start, len(current))
    return {index: (a, b) for index, (a, b) in spans.items() if b > a}


def find_segments(
    episode: Episode, curation: CurationConfig, bad: Range | None = None
) -> list[tuple[str, Range]]:
    """Label the notable stretches.

    * ``death``, ``damage``, ``idle``
    * ``takeover``: a person took over live; ``correction``: they replayed a rewound moment
    * ``handback``: the end of either, with nothing pressed, waiting for the model to resume
    * ``model_bad`` or ``human_bad``: undone by a rewind (pass ``bad`` from ``bad_spans``)
    """
    fps, n = episode.fps, len(episode)
    segments: list[tuple[str, Range]] = []
    health = episode.ram.get("health")
    if health is not None:
        dead = health == 0
        lead = round(curation.death_lead_seconds * fps)
        for start, end in runs(dead):
            # Health is also 0 on title and map screens, which no hit leads up to.
            if start > 0:
                segments.append(("death", (max(start - lead, 0), end)))
        hits = np.flatnonzero((np.diff(health) < 0) & (health[1:] > 0)) + 1
        half = fps // 2
        segments += [("damage", (max(i - half, 0), min(i + half, n))) for i in hits.tolist()]
    idle = episode.stack("action_snes").sum(axis=1) == 0
    segments += [("idle", r) for r in runs(idle, round(curation.idle_seconds * fps))]
    corrected = episode.rows["source"].to_numpy() == Source.CORRECTION
    for start, end in runs(corrected):
        rewound = start == 0 and episode.sidecar.get("parent_episode") is not None
        segments.append(("correction" if rewound else "takeover", (start, end)))
        pressed = np.flatnonzero(~idle[start:end])
        quiet_from = start + int(pressed[-1]) + 1 if len(pressed) else start
        if quiet_from < end:
            segments.append(("handback", (quiet_from, end)))
    if bad is not None:
        human = (episode.rows["source"].to_numpy()[slice(*bad)] == Source.HUMAN).all()
        segments.append(("human_bad" if human else "model_bad", bad))
    return sorted(segments, key=lambda item: item[1])


def subtract(length: int, cuts: list[Range], min_frames: int) -> list[Range]:
    """What is left of ``length`` frames after removing the cuts."""
    keep = np.ones(length, dtype=bool)
    for start, end in cuts:
        keep[max(start, 0) : end] = False
    return runs(keep, min_frames)
