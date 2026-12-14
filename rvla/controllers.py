"""Controllers that let the model play, and the queue that times its actions."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from rvla.actions import make_action
from rvla.config import PolicyConfig
from rvla.policy import InProcessBackend, PolicyBackend, RemoteBackend
from rvla.serve import running_server
from rvla.session import Decision, Source


@dataclass(frozen=True)
class Planned:
    action: np.ndarray
    chunk_step: int  # position in its chunk
    observed: int  # the frame the chunk was planned from


class ActionQueue:
    """Planned actions by the frame they are meant for. Newer chunks replace older ones."""

    def __init__(self, exec_offset: int) -> None:
        self._offset = exec_offset
        self._planned: dict[int, Planned] = {}

    def add(self, chunk: np.ndarray, observed: int) -> None:
        """Schedule a chunk planned from frame ``observed``."""
        start = observed + self._offset
        for step, action in enumerate(chunk):
            self._planned[start + step] = Planned(action, step, observed)

    def pop(self, frame_index: int) -> Planned | None:
        """The action for a frame, if one is planned. Forgets everything up to that frame."""
        planned = self._planned.get(frame_index)
        self._planned = {k: v for k, v in self._planned.items() if k > frame_index}
        return planned

    def clear(self) -> None:
        self._planned.clear()


@dataclass
class PolicyStats:
    """What happened while the model was playing."""

    latency_ms: list[float] = field(default_factory=list)  # per chunk
    staleness: list[int] = field(default_factory=list)  # frames since the observation, per action
    frames: int = 0
    empty: int = 0

    def summary(self) -> dict[str, float]:
        """Percentiles and rates, ready for JSON."""
        out: dict[str, float] = {
            "frames": self.frames,
            "chunks": len(self.latency_ms),
            "empty_queue_pct": 100 * self.empty / max(self.frames, 1),
        }
        for name, values in (("latency_ms", self.latency_ms), ("staleness", self.staleness)):
            if values:
                out[f"{name}_p50"] = float(np.percentile(values, 50))
                out[f"{name}_p95"] = float(np.percentile(values, 95))
                out[f"{name}_max"] = float(np.max(values))
        return out


class _PolicyController:
    """Shared by both modes. Subclasses decide when chunks are asked for and arrive."""

    def __init__(self, config: PolicyConfig, seed: int, allow_menu: bool) -> None:
        self._config = config
        self._allow_menu = allow_menu
        self._seed = seed
        self._episode = -1
        self.queue = ActionQueue(config.exec_offset)
        self.stats = PolicyStats()
        self._last_action = make_action()
        self._last_observed: int | None = None

    def reset(self) -> None:
        self.queue.clear()
        self._last_action = make_action()
        self._last_observed = None
        self._episode += 1

    def decide(self, frame: np.ndarray, frame_index: int) -> Decision:
        self._plan(frame, frame_index)
        planned = self.queue.pop(frame_index)
        self.stats.frames += 1
        if planned is None:
            # The first frames of an episode count too: nothing is planned for them yet.
            self.stats.empty += 1
            action = self._last_action if self._config.on_empty == "hold" else make_action()
            return Decision(action, Source.MODEL, self._allow_menu)
        self.stats.staleness.append(frame_index - planned.observed)
        self._last_action = planned.action
        return Decision(
            planned.action,
            Source.MODEL,
            self._allow_menu,
            model_action=planned.action,
            chunk_step=planned.chunk_step,
        )

    def _plan(self, frame: np.ndarray, frame_index: int) -> None:
        raise NotImplementedError

    def _is_due(self, frame_index: int) -> bool:
        last = self._last_observed
        return last is None or frame_index - last >= self._config.replan_every

    def _noise_seed(self, frame_index: int) -> int:
        """Fixed by the run seed, episode and frame, so step-locked runs can be repeated."""
        sequence = np.random.SeedSequence([self._seed, self._episode, frame_index])
        return int(sequence.generate_state(1)[0])


class StepLockedController(_PolicyController):
    """The emulator waits for the model, so latency cannot affect play."""

    def __init__(
        self, config: PolicyConfig, seed: int, backend: PolicyBackend, allow_menu: bool = False
    ) -> None:
        super().__init__(config, seed, allow_menu)
        self._backend = backend

    def _plan(self, frame: np.ndarray, frame_index: int) -> None:
        if not self._is_due(frame_index):
            return
        start = time.perf_counter()
        chunk = self._backend.predict(frame, self._noise_seed(frame_index))
        self.stats.latency_ms.append((time.perf_counter() - start) * 1000)
        self.queue.add(chunk, frame_index)
        self._last_observed = frame_index


class RealtimeController(_PolicyController):
    """The game never waits. Actions whose frame has passed when a chunk arrives are dropped."""

    def __init__(
        self, config: PolicyConfig, seed: int, backend: RemoteBackend, allow_menu: bool = False
    ) -> None:
        super().__init__(config, seed, allow_menu)
        self._backend = backend
        self._in_flight: tuple[int, int, float] | None = None  # episode, frame, time sent

    def _plan(self, frame: np.ndarray, frame_index: int) -> None:
        if self._in_flight is not None:
            chunk = self._backend.poll()
            if chunk is not None:
                episode, observed, sent = self._in_flight
                self._in_flight = None
                self.stats.latency_ms.append((time.perf_counter() - sent) * 1000)
                if episode == self._episode:  # else it was planned before a reset or rewind
                    self.queue.add(chunk, observed)
        if self._in_flight is None and self._is_due(frame_index):
            self._backend.submit(frame, self._noise_seed(frame_index))
            self._in_flight = (self._episode, frame_index, time.perf_counter())
            self._last_observed = frame_index


Mode = Literal["step_locked", "realtime"]


@contextlib.contextmanager
def policy_controller(
    config: PolicyConfig, checkpoint: Path, mode: Mode, seed: int, allow_menu: bool = False
) -> Iterator[StepLockedController | RealtimeController]:
    """Load a model, here or in a server process, and give back a controller that plays it."""
    with contextlib.ExitStack() as cleanup:
        if mode == "realtime":
            cleanup.enter_context(running_server(config, checkpoint))
            remote = RemoteBackend(config)
            cleanup.callback(remote.close)
            yield RealtimeController(config, seed, remote, allow_menu)
        else:
            local = InProcessBackend(config, checkpoint)
            cleanup.callback(local.close)
            yield StepLockedController(config, seed, local, allow_menu)
