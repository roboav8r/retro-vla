"""Coaching: the model plays, and a person takes over whenever it goes wrong."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from rvla.actions import BUTTON_INDEX, BUTTON_PRESS_THRESHOLD
from rvla.config import CoachConfig, PadConfig
from rvla.env import GameEnv
from rvla.episodes import Episode
from rvla.events import EventType
from rvla.gamepad import is_human_active
from rvla.recorder import frame_hash
from rvla.session import Controller, Decision, Source, StartPoint


class CoachController:
    """Lets the model play until the person touches the pad, and again once they let go.

    The model keeps planning meanwhile. Its proposals are recorded beside the person's
    actions, and it can resume without a gap.
    """

    def __init__(
        self,
        policy: Controller,
        read_human: Callable[[], np.ndarray],
        pad: PadConfig,
        coach: CoachConfig,
        menu_buttons: Sequence[str] = (),
    ) -> None:
        self._policy = policy
        self._read = read_human
        self._pad = pad
        self._idle_limit = coach.handback_idle_frames
        self._handback = BUTTON_INDEX[coach.handback_button]
        self._ignore = (coach.handback_button, *menu_buttons)
        self.log: Callable[[EventType], None] = lambda event: None  # set to Session.log
        self.reset()

    def reset(self) -> None:
        self._policy.reset()
        self.in_control = False
        self._idle = 0
        self._has_acted = False
        self._must_release = True  # a button still held from before is not a takeover

    def take_over(self) -> None:
        """Give the person control, until they have done something and then let go."""
        self.in_control = True
        self._idle = 0
        self._has_acted = False
        self.log(EventType.TAKEOVER_START)

    def decide(self, frame: np.ndarray, frame_index: int) -> Decision:
        planned = self._policy.decide(frame, frame_index)
        human = self._read()
        wants_handback = human[self._handback] > BUTTON_PRESS_THRESHOLD
        human[self._handback] = 0.0  # ours, not the game's
        active = is_human_active(human, self._pad, self._ignore)
        if self.in_control:
            self._idle = 0 if active else self._idle + 1
            self._has_acted |= active
            if wants_handback:
                self._release(EventType.HANDBACK)
            elif self._has_acted and self._idle >= self._idle_limit:
                self._release(EventType.TAKEOVER_END)
        elif not active:
            self._must_release = False
        elif not self._must_release:
            self.take_over()
            self._has_acted = True
        if not self.in_control:
            return planned
        return Decision(human, Source.CORRECTION, model_action=planned.model_action)

    def _release(self, event: EventType) -> None:
        self.in_control = False
        self._must_release = True
        self.log(event)


def point_at(env: GameEnv, episode: Episode, frame: int) -> StartPoint:
    """Replay a recorded episode up to a frame, to start again from there."""
    import gzip

    if not 0 < frame < len(episode):
        raise ValueError(f"{episode.key} has no frame {frame} to start from")
    state = episode.root / "states" / f"episode_{episode.index:06d}.state"
    env.reset()  # a new environment refuses to step before this
    env.set_state(gzip.decompress(state.read_bytes()))
    for pressed in episode.stack("action_snes")[:frame]:
        image, _, _, ram = env.step(pressed.astype(np.uint8))
    if frame_hash(image) != int(episode.rows["frame_hash"][frame]):
        raise RuntimeError(f"{episode.key} does not replay exactly")
    return StartPoint(f"{episode.key}@{frame}", env.get_state(), image, ram)


def coaching_report(episodes: Sequence[Episode]) -> dict[str, Any]:
    """How much help the model needed. Rates are per minute that it played itself."""
    fps = episodes[0].fps
    sources = np.concatenate([e.rows["source"].to_numpy() for e in episodes])
    events = [(e, event) for e in episodes for event in e.sidecar["events"]]
    takeovers = sum(
        event["type"] == "takeover_start"
        and not (event["frame"] == 0 and e.sidecar["parent_episode"] is not None)
        for e, event in events
    )
    flags = sum(event["type"] == "bad_flag" for _, event in events)
    minutes = float((sources == Source.MODEL).sum()) / fps / 60
    reasons = [e.sidecar["reason"] for e in episodes if e.sidecar["reason"]]
    return {
        "model_minutes": round(minutes, 2),
        "corrected_seconds": round(float((sources == Source.CORRECTION).sum()) / fps, 1),
        "takeovers": takeovers,
        "bad_flags": flags,
        "takeovers_per_min": round(takeovers / minutes, 2) if minutes else None,
        "bad_flags_per_min": round(flags / minutes, 2) if minutes else None,
        "reasons": {r: reasons.count(r) for r in sorted(set(reasons))},
    }
