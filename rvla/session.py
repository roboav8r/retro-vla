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
class EpisodeInfo:
    """Where an episode started. Children of a rewind point back to their parent."""

    number: int
    start_state: str  # name of the save state the session was started from
    initial_state: bytes  # emulator state before frame 0, for exact replay
    parent_episode: int | None = None
    branch_frame: int | None = None
    reason: str | None = None
    branch_state: str | None = None  # save state file written for the branch point


@dataclass(frozen=True)
class StartPoint:
    """A moment to start episodes from."""

    name: str
    state: bytes
    frame: np.ndarray
    ram: dict[str, int]


def load_start(env: GameEnv, name: str, values: dict[str, int] | None = None) -> StartPoint:
    """Load a named save state, optionally overwriting RAM variables such as health."""
    frame, ram = env.load_state(name)
    if values:
        for variable, value in values.items():
            env.set_ram_var(variable, value)
        frame, _, _, ram = env.step(np.zeros(len(env.config.buttons), dtype=np.uint8))
    return StartPoint(name, env.get_state(), frame, ram)


@dataclass(frozen=True)
class Snapshot:
    episode: int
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
    event: EventType  # the last event logged just before this step


class SessionListener(Protocol):
    """Told about everything that happens. Episodes with no steps are never reported."""

    def on_start(self, info: EpisodeInfo) -> None: ...

    def on_step(self, step: Step) -> None: ...

    def on_end(self, info: EpisodeInfo, events: list[Event]) -> None: ...


class Session:
    """Runs one episode at a time on one emulator."""

    def __init__(
        self,
        env: GameEnv,
        mapper: ActionMapper,
        controller: Controller,
        rewind: RewindConfig,
        listeners: tuple[SessionListener, ...] = (),
    ) -> None:
        self._env = env
        self._mapper = mapper
        self.controller = controller
        self._listeners = listeners
        self._every = rewind.snapshot_every
        capacity = int(rewind.buffer_seconds * env.config.game.fps / self._every) + 1
        self.snapshots: deque[Snapshot] = deque(maxlen=capacity)
        self.events: list[Event] = []
        self.frame_index = 0
        self._next_number = 0
        self._pending = EventType.NONE
        self._start: StartPoint | None = None
        self.reset()

    def reset(self) -> None:
        """End the current episode and start again from the same start point."""
        if self._start is not None:
            self.start_from(self._start)
            return
        self.end_episode()
        self.frame, self.ram = self._env.reset()
        self.snapshots.clear()
        self._begin(EpisodeInfo(self._next_number, self._env.state_name, self._env.get_state()))

    def start_from(self, point: StartPoint) -> None:
        """End the current episode and start one from here. ``reset`` comes back here too."""
        self.end_episode()
        self._start = point
        self._env.set_state(point.state)
        self.frame, self.ram = point.frame, dict(point.ram)
        self.snapshots.clear()
        self._begin(EpisodeInfo(self._next_number, point.name, point.state))

    def end_episode(self) -> None:
        """Report the current episode as finished. Call once more when the session is over."""
        if self.frame_index > 0:
            for listener in self._listeners:
                listener.on_end(self.episode, list(self.events))
            self._next_number += 1
        self.frame_index = 0

    def _begin(self, info: EpisodeInfo) -> None:
        self.episode = info
        self.frame_index = 0
        self.done = False
        self.events = []
        self._pending = EventType.NONE
        self.controller.reset()

    def step(self) -> Step:
        """Ask the controller for an action and advance one frame."""
        if self.done:
            raise RuntimeError("episode is over; call reset() or rewind()")
        if self.frame_index == 0:
            for listener in self._listeners:
                listener.on_start(self.episode)
        if self.frame_index % self._every == 0:
            self.snapshots.append(self.snapshot())

        decision = self.controller.decide(self.frame, self.frame_index)
        action = self._mapper.sanitize(decision.action, decision.allow_menu)
        emulator_action = self._mapper.to_emulator(action)
        frame, reward, done, ram = self._env.step(emulator_action)
        step = Step(
            frame_index=self.frame_index,
            frame=self.frame,
            ram=self.ram,
            action=action,
            emulator_action=emulator_action,
            reward=reward,
            done=done,
            decision=decision,
            event=self._pending,
        )
        self._pending = EventType.NONE
        self.frame, self.ram, self.done = frame, ram, done
        self.frame_index += 1
        for listener in self._listeners:
            listener.on_step(step)
        return step

    def snapshot(self) -> Snapshot:
        """Capture the current moment."""
        return Snapshot(
            self.episode.number,
            self.frame_index,
            self._env.get_state(),
            self.frame.copy(),
            dict(self.ram),
        )

    def rewind(
        self, snapshot: Snapshot, reason: str | None = None, branch_state: str | None = None
    ) -> None:
        """Jump back to a snapshot, as a new episode branching off the one it came from.

        Older snapshots stay available, so it is possible to rewind further back later.
        """
        self.log(EventType.REWIND, to_episode=snapshot.episode, to_frame=snapshot.frame_index)
        start_state = self.episode.start_state
        self.end_episode()
        self._env.set_state(snapshot.state)
        self.frame, self.ram = snapshot.frame, dict(snapshot.ram)
        key = (snapshot.episode, snapshot.frame_index)
        while self.snapshots and (self.snapshots[-1].episode, self.snapshots[-1].frame_index) > key:
            self.snapshots.pop()
        self._begin(
            EpisodeInfo(
                self._next_number,
                start_state,
                snapshot.state,
                parent_episode=snapshot.episode,
                branch_frame=snapshot.frame_index,
                reason=reason,
                branch_state=branch_state,
            )
        )

    def log(self, event: EventType, **data: Any) -> None:
        """Record an event at the current frame."""
        self.events.append(Event(event, self.frame_index, data))
        self._pending = event
