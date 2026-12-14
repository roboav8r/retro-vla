"""Records sessions as LeRobot v3 datasets, with a JSON sidecar and start state per episode.

Layout of ``data/<name>-<time>/``::

    data/ meta/ videos/            the LeRobot dataset
    sidecars/episode_000000.json   where the episode came from, and its events
    states/episode_000000.state    exact emulator state before frame 0
    events.jsonl                   every event in the dataset, one per line

Writing happens in another process so encoding cannot slow the game. Every session makes its
own dataset, so a crash cannot damage earlier ones.
"""

from __future__ import annotations

import gzip
import json
import multiprocessing as mp
import queue
import shutil
import signal
import time
import traceback
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rvla.actions import ACTION_DIM, ACTION_NAMES
from rvla.config import GameConfig, RecordConfig
from rvla.events import Event
from rvla.provenance import git_commit
from rvla.session import EpisodeInfo, Source, Step

IMAGE_KEY = "observation.image"
RAM_PREFIX = "ram."
_START_TIMEOUT = 120.0  # importing LeRobot is slow
_CLOSE_TIMEOUT = 600.0


@dataclass(frozen=True)
class EpisodeContext:
    """Facts about a session that the session itself does not know."""

    checkpoint: str | None = None
    dagger_round: int | None = None
    policy: dict[str, Any] | None = None  # how the model was run: mode, timing, seed


def frame_hash(frame: np.ndarray) -> int:
    """CRC of the raw frame. Lets replays be checked exactly although the video is lossy."""
    return zlib.crc32(np.ascontiguousarray(frame))


def dataset_features(config: GameConfig) -> dict[str, dict[str, Any]]:
    """LeRobot feature spec for a game."""

    def scalar(dtype: str) -> dict[str, Any]:
        return {"dtype": dtype, "shape": (1,), "names": None}

    action = {"dtype": "float32", "shape": (ACTION_DIM,), "names": list(ACTION_NAMES)}
    return {
        IMAGE_KEY: {
            "dtype": "video",
            "shape": (*config.game.frame_size, 3),
            "names": ["height", "width", "channels"],
        },
        "action": action,
        "model_action": dict(action),
        "action_snes": {
            "dtype": "int64",
            "shape": (len(config.buttons),),
            "names": list(config.buttons),
        },
        "reward": scalar("float32"),
        "intervention": scalar("bool"),
        "source": scalar("int64"),
        "chunk_step": scalar("int64"),
        "event": scalar("int64"),
        "frame_hash": scalar("int64"),
        **{RAM_PREFIX + name: scalar("int64") for name in config.ram_vars},
    }


def step_to_frame(step: Step, task: str) -> dict[str, Any]:
    """Convert a step to a LeRobot frame. The image is what was seen before the action."""

    def scalar(value: float, dtype: type) -> np.ndarray:
        return np.array([value], dtype=dtype)

    decision = step.decision
    model_action = decision.model_action
    if model_action is None:
        model_action = np.full(ACTION_DIM, np.nan)
    return {
        IMAGE_KEY: step.frame,
        "action": step.action.astype(np.float32),
        "model_action": np.asarray(model_action, dtype=np.float32),
        "action_snes": step.emulator_action.astype(np.int64),
        "reward": scalar(step.reward, np.float32),
        "intervention": scalar(decision.source is Source.CORRECTION, np.bool_),
        "source": scalar(decision.source, np.int64),
        "chunk_step": scalar(decision.chunk_step, np.int64),
        "event": scalar(step.event, np.int64),
        "frame_hash": scalar(frame_hash(step.frame), np.int64),
        **{RAM_PREFIX + name: scalar(value, np.int64) for name, value in step.ram.items()},
        "task": task,
    }


class Recorder:
    """Session listener that hands steps to the writer process."""

    def __init__(
        self, config: GameConfig, record: RecordConfig, name: str, context: EpisodeContext
    ) -> None:
        record.root.mkdir(parents=True, exist_ok=True)
        free_gb = shutil.disk_usage(record.root).free / 1e9
        if free_gb < record.min_free_gb:
            raise RuntimeError(
                f"only {free_gb:.1f} GB free in {record.root}, need {record.min_free_gb} GB"
            )
        self._config = config
        self._context = context
        self._git_commit = git_commit()
        self.root = record.root / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
        # Spawn, not fork: the emulator, SDL and CUDA do not survive forking.
        ctx = mp.get_context("spawn")
        self._inbox: Any = ctx.Queue()
        self._outbox: Any = ctx.Queue()
        self._process = ctx.Process(
            target=_writer_main,
            args=(self._inbox, self._outbox, self.root, config, record),
            daemon=True,
        )
        self._process.start()
        self._receive(_START_TIMEOUT)

    def on_start(self, info: EpisodeInfo) -> None:
        self._total_reward = 0.0
        self._length = 0

    def on_step(self, step: Step) -> None:
        if not self._process.is_alive():
            self._receive(1.0)  # raises with the writer's error
        self._inbox.put(("step", step_to_frame(step, self._config.game.task)))
        self._total_reward += step.reward
        self._length += 1

    def on_end(self, info: EpisodeInfo, events: list[Event]) -> None:
        sidecar = {
            "episode": info.number,
            "length": self._length,
            "game": self._config.game.id,
            "start_state": info.start_state,
            "parent_episode": info.parent_episode,
            "branch_frame": info.branch_frame,
            "reason": info.reason,
            "branch_state": info.branch_state,
            "total_reward": self._total_reward,
            "config_hash": self._config.hash,
            "git_commit": self._git_commit,
            **asdict(self._context),
            "events": [
                {"type": e.type.name.lower(), "frame": e.frame, "data": e.data} for e in events
            ],
        }
        self._inbox.put(("end", sidecar, info.initial_state))

    def close(self) -> int:
        """Finish writing. Returns the number of episodes saved."""
        self._inbox.put(("close",))
        saved = self._receive(_CLOSE_TIMEOUT)
        self._process.join()
        return saved

    def _receive(self, timeout: float) -> Any:
        deadline = time.monotonic() + timeout
        while True:
            try:
                status, value = self._outbox.get(timeout=0.5)
                break
            except queue.Empty:
                if not self._process.is_alive() and self._outbox.empty():
                    raise RuntimeError("the recorder process died") from None
                if time.monotonic() > deadline:
                    raise TimeoutError("the recorder process is not responding") from None
        if status == "error":
            raise RuntimeError(f"the recorder failed:\n{value}")
        return value


def _writer_main(
    inbox: Any, outbox: Any, root: Path, config: GameConfig, record: RecordConfig
) -> None:
    # Ctrl+C reaches the whole process group; let the parent decide when to stop.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        writer = _Writer(root, config, record)
        outbox.put(("ok", None))
        parent = mp.parent_process()
        while True:
            try:
                kind, *payload = inbox.get(timeout=1.0)
            except queue.Empty:
                if parent is not None and not parent.is_alive():
                    break  # the game crashed: keep the finished episodes
                continue
            if kind == "step":
                writer.add(payload[0])
            elif kind == "end":
                writer.end_episode(*payload)
            else:
                break
        outbox.put(("ok", writer.close()))
    except Exception:
        outbox.put(("error", traceback.format_exc()))


class _Writer:
    """Runs in the writer process."""

    def __init__(self, root: Path, config: GameConfig, record: RecordConfig) -> None:
        from lerobot.configs.video import RGBEncoderConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self._root = root
        self._saved = 0
        self._dataset = LeRobotDataset.create(
            repo_id=f"local/{root.name}",
            fps=config.game.fps,
            features=dataset_features(config),
            root=root,
            use_videos=True,
            rgb_encoder=RGBEncoderConfig(
                # 4:4:4 keeps full color resolution, which matters for pixel art.
                vcodec="h264",
                pix_fmt="yuv444p",
                crf=record.crf,
                g=record.keyframe_every,
                preset=record.preset,
            ),
            metadata_buffer_size=1,
            streaming_encoding=True,
            # The default drops frames when busy, which would misalign frames and actions.
            encoder_drop_on_full=False,
        )
        (root / "sidecars").mkdir()
        (root / "states").mkdir()

    def add(self, frame: dict[str, Any]) -> None:
        self._dataset.add_frame(frame)

    def end_episode(self, sidecar: dict[str, Any], initial_state: bytes) -> None:
        index = self._dataset.meta.total_episodes
        if index != sidecar["episode"]:
            raise RuntimeError(f"episode numbering is off: {index} != {sidecar['episode']}")
        self._dataset.save_episode()
        name = f"episode_{index:06d}"
        with gzip.open(self._root / "states" / f"{name}.state", "wb") as f:
            f.write(initial_state)
        (self._root / "sidecars" / f"{name}.json").write_text(json.dumps(sidecar, indent=2))
        with open(self._root / "events.jsonl", "a") as f:
            for event in sidecar["events"]:
                f.write(json.dumps({"episode": index, **event}) + "\n")
        self._saved += 1

    def close(self) -> int:
        self._dataset.finalize()
        return self._saved
