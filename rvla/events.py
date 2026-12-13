"""Events logged during a session. The codes are stored per frame, so never renumber them."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any


class EventType(IntEnum):
    NONE = 0
    TAKEOVER_START = 1
    TAKEOVER_END = 2
    HANDBACK = 3
    BAD_FLAG = 4
    REWIND = 5
    SAVE_STATE = 6
    MARK_BAD_EPISODE = 7


@dataclass(frozen=True)
class Event:
    type: EventType
    frame: int  # index of the next frame to be stepped when the event happened
    data: dict[str, Any] = field(default_factory=dict)
