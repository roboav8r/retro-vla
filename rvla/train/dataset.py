"""Turns the episodes in a split into training samples for NitroGen.

A sample is one frame and the 18 actions that start ``exec_offset`` frames after it, which is
exactly when ``rvla.controllers`` would execute them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch.utils.data import Dataset

from rvla.actions import ActionMapper, split_action
from rvla.config import FrameFit, GameConfig, TrainDataConfig
from rvla.episodes import Episode, Range, load_episodes
from rvla.policy import prepare_frame
from rvla.session import Source

if TYPE_CHECKING:
    from nitrogen.mm_tokenizers import NitrogenTokenizer
    from torchcodec.decoders import VideoDecoder

_MODEL_KEYS = (
    "images", "dropped_images", "vl_token_ids", "sa_token_ids", "vl_attn_mask",
    "embodiment_id", "has_real_action", "actions", "actions_mask",
)  # fmt: skip


@dataclass(frozen=True)
class SplitFile:
    """A split written by ``scripts/export_split.py``, with its recordings loaded."""

    path: Path
    content: dict[str, Any]
    episodes: list[tuple[Episode, list[Range]]]


def load_split(path: Path, data_dir: Path, config: GameConfig) -> SplitFile:
    """Read a split file and the recordings it names."""
    content = json.loads(path.read_text())
    if content["game"] != config.game.id:
        raise ValueError(f"{path.name} is for {content['game']}, not {config.game.id}")
    recordings: dict[str, list[Episode]] = {}
    episodes = []
    for entry in content["episodes"]:
        name = entry["recording"]
        if name not in recordings:
            recordings[name] = load_episodes(data_dir / name)
        ranges = [(start, end) for start, end in entry["ranges"]]
        episodes.append((recordings[name][entry["episode"]], ranges))
    return SplitFile(path, content, episodes)


def chunk_starts(
    ranges: list[Range], active: np.ndarray, offset: int, horizon: int, min_active: float
) -> np.ndarray:
    """Frames that can be trained on.

    The frame and its whole chunk must lie in one range, so nothing that was cut (a death,
    say) is learned from. ``active`` says which frames had anything pressed.
    """
    starts = [np.arange(a, b - offset - horizon + 1) for a, b in ranges]
    frames = np.concatenate(starts) if starts else np.zeros(0, int)
    total = np.concatenate([[0], np.cumsum(active)])
    pressed = total[frames + offset + horizon] - total[frames + offset]
    return frames[pressed >= min_active * horizon]


class ChunkDataset(Dataset):
    """Frames with their action chunks, encoded by NitroGen's own tokenizer."""

    def __init__(
        self,
        split: SplitFile,
        config: GameConfig,
        data: TrainDataConfig,
        tokenizer: NitrogenTokenizer,
        frame_fit: FrameFit,
        exec_offset: int,
    ) -> None:
        if not tokenizer.training:
            raise ValueError("the tokenizer must be in training mode to encode actions")
        self._tokenizer = tokenizer
        self._fit = frame_fit
        self._offset = exec_offset
        self._horizon = tokenizer.action_horizon
        self._episodes = [episode for episode, _ in split.episodes]
        mapper = ActionMapper(config)
        self._targets = [
            mapper.training_targets(e.stack("action"), data.directions) for e in self._episodes
        ]
        self._decoders: dict[Path, VideoDecoder] = {}  # opened in each worker

        index, weights = [], []
        for number, (episode, ranges) in enumerate(split.episodes):
            active = np.abs(self._targets[number]).max(axis=1) > 0
            frames = chunk_starts(ranges, active, exec_offset, self._horizon, data.min_active)
            index.append(np.stack([np.full(len(frames), number), frames], axis=1))
            # What counts is who played the actions, not who played the frame.
            source = episode.rows["source"].to_numpy()[frames + exec_offset]
            weights.append(np.where(source == Source.CORRECTION, data.correction_weight, 1.0))
        self.index = np.concatenate(index)
        self.weights = np.concatenate(weights)
        if not len(self.index):
            raise ValueError(f"{split.path.name} has no usable chunks")

    def __len__(self) -> int:
        return len(self.index)

    def frame(self, i: int) -> np.ndarray:
        """The raw frame of a sample."""
        number, frame = self.index[i]
        episode = self._episodes[number]
        decoder = self._decoders.get(episode.video_path)
        if decoder is None:
            from torchcodec.decoders import VideoDecoder

            decoder = VideoDecoder(str(episode.video_path), dimension_order="NHWC")
            self._decoders[episode.video_path] = decoder
        first = round(episode.video_start * episode.fps)
        return decoder[first + int(frame)].numpy()

    def target(self, i: int) -> np.ndarray:
        """The chunk of a sample in the layout of ``rvla.actions``, shape ``(18, 25)``."""
        number, frame = self.index[i]
        start = frame + self._offset
        return self._targets[number][start : start + self._horizon]

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        image = prepare_frame(self.frame(i), self._fit)
        buttons, j_left, j_right = split_action(self.target(i)[None])
        encoded = self._tokenizer.encode(
            {
                # Still 0 to 255: normalized on the GPU, see ``finetune.to_batch``.
                "frames": torch.from_numpy(image).permute(2, 0, 1)[None],
                "dropped_frames": np.zeros(1, dtype=bool),
                "game": None,
                "buttons": buttons,
                "j_left": j_left,
                "j_right": j_right,
            }
        )
        return {key: torch.as_tensor(encoded[key]) for key in _MODEL_KEYS}
