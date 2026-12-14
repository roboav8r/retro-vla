"""Turns curated episodes into train and validation allowlists (``data/splits/*.json``)."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rvla.config import GameConfig, SplitConfig
from rvla.episodes import Range, subtract
from rvla.provenance import git_commit


@dataclass(frozen=True)
class SplitEpisode:
    """The usable frames of one episode. Ranges are frame indices, end not included."""

    recording: str
    episode: int
    start_state: str
    lineage: int  # the episode that rewinds in this recording branched from
    ranges: list[Range] = field(default_factory=list)

    @property
    def frames(self) -> int:
        return sum(end - start for start, end in self.ranges)


def usable_episodes(samples: Any, config: GameConfig, split: SplitConfig) -> list[SplitEpisode]:
    """Apply the tags, segments and sources of FiftyOne samples.

    Episodes that start from an evaluation state are never used, so evaluation stays fair.
    """
    held_back = {e.state for e in config.eval_states}
    excluded = set(split.exclude_tags)
    parents = {(s.recording, s.episode_index): s.parent_episode for s in samples}
    result = []
    for sample in samples:
        if excluded & set(sample.tags) or sample.started_from in held_back:
            continue
        cuts = [
            (detection.support[0] - 1, detection.support[1])
            for detection in (sample.segments.detections if sample.segments else [])
            if detection.label in split.exclude_labels or excluded & set(detection.tags)
        ]
        sources = samples.select(sample.id).values("frames.source")[0]
        allowed = {*split.sources, *(["model"] if split.good_tag in sample.tags else [])}
        cuts += [(i, i + 1) for i, s in enumerate(sources) if s not in allowed]
        ranges = subtract(sample.num_frames, cuts, split.min_frames)
        if ranges:
            root = sample.episode_index
            while (parent := parents.get((sample.recording, root))) is not None:
                root = parent
            result.append(
                SplitEpisode(
                    sample.recording, sample.episode_index, sample.started_from, root, ranges
                )
            )
    return result


def split_episodes(
    episodes: list[SplitEpisode], split: SplitConfig
) -> tuple[list[SplitEpisode], list[SplitEpisode], str]:
    """Use recordings made for validation, or else hold some out.

    Holds out whole start states, or whole episodes if there are too few states.

    Returns train, validation and how the split was made. Episodes joined by rewinds share
    footage, so they always stay together.
    """
    chosen = [e for e in episodes if e.recording.startswith(split.val_prefix)]
    if chosen and len(chosen) < len(episodes):
        return [e for e in episodes if e not in chosen], chosen, "recording name"
    for rule, key in (
        ("start state", lambda e: e.start_state),
        ("episode", lambda e: (e.recording, e.lineage)),
    ):
        held = _hold_out(episodes, key, split)
        if held:
            train = [e for e in episodes if key(e) not in held]
            return train, [e for e in episodes if key(e) in held], rule
    return episodes, [], "none (not enough episodes)"


def _hold_out(
    episodes: list[SplitEpisode], key: Callable[[SplitEpisode], Any], split: SplitConfig
) -> set[Any]:
    sizes: dict[Any, int] = defaultdict(int)
    for episode in episodes:
        sizes[key(episode)] += episode.frames
    target = split.val_fraction * sum(sizes.values())
    order = sorted(sizes, key=str)
    random.Random(split.seed).shuffle(order)
    held: set[Any] = set()
    size = 0
    for name in order:
        # Overshooting is fine as long as it lands closer to the target than stopping short.
        if abs(size + sizes[name] - target) < abs(size - target):
            held.add(name)
            size += sizes[name]
    return held


def write_split(
    path: Path, episodes: list[SplitEpisode], config: GameConfig, split: SplitConfig, rule: str
) -> None:
    """Write one allowlist, with what is needed to trace it back."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = {
        "game": config.game.id,
        "config_hash": config.hash,
        "git_commit": git_commit(),
        "settings": split.model_dump(mode="json"),
        "held_out_by": rule,
        "frames": sum(e.frames for e in episodes),
        "episodes": [asdict(e) for e in episodes],
    }
    path.write_text(json.dumps(content, indent=1))
