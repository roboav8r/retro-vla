"""The session core shared by human play, policy rollouts and DAgger.

It owns stepping, the rolling snapshot buffer and the event log, and knows nothing about
windows or clocks. Who decides the action is a ``Controller``, so takeovers and corrections
are controllers and calls to ``rewind``, not new loops.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Protocol

import numpy as np

from rvla.actions import ActionMapper
from rvla.config import RewindConfig
from rvla.env import GameEnv
from rvla.events import Event, EventType


class Source(IntEnum):
    """Who produced an action. Stored per frame, so never renumber."""

    HUMAN = 0
    MODEL = 1
    CORRECTION = 2


@dataclass(frozen=True)
class Decision:
    """A controller's choice for one frame."""

    action: np.ndarray  # 25-dim
    source: Source
    allow_menu: bool = False
    model_action: np.ndarray | None = None  # the model's proposal, if one is running
    chunk_step: int = -1


class Controller(Protocol):
    def decide(self, frame: np.ndarray, frame_index: int) -> Decision: ...

    def reset(self) -> None:
        """Forget queued actions. Called after a reset or rewind."""
        ...


@dataclass(frozen=True)
class Snapshot:
    frame_index: int
    state: bytes
    frame: np.ndarray  # what was on screen, since states do not redraw until stepped
    ram: dict[str, int]


@dataclass(frozen=True)
class Step:
    """One transition: ``frame`` was seen, then ``action`` was executed."""

    frame_index: int
    frame: np.ndarray
    ram: dict[str, int]
    action: np.ndarray
    emulator_action: np.ndarray
    reward: float
    done: bool
    decision: Decision


class StepListener(Protocol):
    def __call__(self, step: Step) -> None: ...


class Session:
    """Runs one episode at a time on one emulator."""

    def __init__(
        self,
        env: GameEnv,
        mapper: ActionMapper,
        controller: Controller,
        rewind: RewindConfig,
        listeners: tuple[StepListener, ...] = (),
    ) -> None:
        self._env = env
        self._mapper = mapper
        self.controller = controller
        self._listeners = listeners
        self._every = rewind.snapshot_every
        capacity = int(rewind.buffer_seconds * env.config.game.fps / self._every) + 1
        self.snapshots: deque[Snapshot] = deque(maxlen=capacity)
        self.events: list[Event] = []
        self.reset()

    def reset(self) -> None:
        """Start a new episode from the environment's start state."""
        self.frame, self.ram = self._env.reset()
        self.frame_index = 0
        self.done = False
        self.snapshots.clear()
        self.events.clear()
        self.controller.reset()

    def step(self) -> Step:
        """Ask the controller for an action and advance one frame."""
        if self.done:
            raise RuntimeError("episode is over; call reset() or rewind()")
        if self.frame_index % self._every == 0:
            self.snapshots.append(self.snapshot())

        decision = self.controller.decide(self.frame, self.frame_index)
        action = self._mapper.sanitize(decision.action, decision.allow_menu)
        emulator_action = self._mapper.to_emulator(action)
        frame, reward, done, ram = self._env.step(emulator_action)
        step = Step(
            self.frame_index, self.frame, self.ram, action, emulator_action, reward, done, decision
        )
        self.frame, self.ram, self.done = frame, ram, done
        self.frame_index += 1
        for listener in self._listeners:
            listener(step)
        return step

    def snapshot(self) -> Snapshot:
        """Capture the current moment."""
        return Snapshot(self.frame_index, self._env.get_state(), self.frame.copy(), dict(self.ram))

    def rewind(self, snapshot: Snapshot) -> None:
        """Jump back to a snapshot and drop any that came after it."""
        self.log(EventType.REWIND, to_frame=snapshot.frame_index)
        self._env.set_state(snapshot.state)
        self.frame, self.ram = snapshot.frame, dict(snapshot.ram)
        self.frame_index = snapshot.frame_index
        self.done = False
        while self.snapshots and self.snapshots[-1].frame_index >= snapshot.frame_index:
            self.snapshots.pop()
        self.controller.reset()

    def log(self, event: EventType, **data: Any) -> None:
        """Record an event at the current frame."""
        self.events.append(Event(event, self.frame_index, data))
