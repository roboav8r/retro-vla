"""Window and frame pacing."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Sequence

import numpy as np
import pygame
from pygame._sdl2 import video

_SPIN_SECONDS = 0.0015  # sleep() can overshoot, so busy-wait the last stretch
_MAX_LAG_FRAMES = 3


class Pacer:
    """Holds a loop to a fixed rate on the wall clock."""

    def __init__(self, fps: float) -> None:
        self._period = 1.0 / fps
        self.intervals: deque[float] = deque(maxlen=36_000)
        self.restart()

    def restart(self) -> None:
        """Forget the schedule, e.g. after a pause."""
        self._last: float | None = None
        self._deadline = time.perf_counter() + self._period

    def wait(self) -> None:
        """Sleep until the next frame is due."""
        remaining = self._deadline - time.perf_counter()
        if remaining > _SPIN_SECONDS:
            time.sleep(remaining - _SPIN_SECONDS)
        while (now := time.perf_counter()) < self._deadline:
            pass
        if self._last is not None:
            self.intervals.append(now - self._last)
        self._last = now
        # After a long stall, start afresh instead of racing to catch up.
        late = now - self._deadline > _MAX_LAG_FRAMES * self._period
        self._deadline = (now if late else self._deadline) + self._period

    def summary(self) -> str:
        """One-line timing report."""
        if not self.intervals:
            return "no frames timed"
        ms = np.array(self.intervals) * 1000
        slow = (ms > 1500 * self._period).mean() * 100
        return (
            f"{1000 / ms.mean():.2f} fps, frame time p50 {np.percentile(ms, 50):.2f} ms, "
            f"p99 {np.percentile(ms, 99):.2f} ms, max {ms.max():.1f} ms, {slow:.2f}% late"
        )


class Window:
    """Shows emulator frames at an integer upscale, with optional text lines.

    Uses an explicit renderer with vsync off. SDL's default window surface blocks on the
    monitor's refresh, which made frames late on a 100 Hz display (docs/FINDINGS.md).
    """

    def __init__(self, title: str, frame_size: tuple[int, int], scale: int) -> None:
        pygame.display.init()
        pygame.font.init()
        height, width = frame_size
        self._frame_size = (width, height)
        self._area = pygame.Rect(0, 0, width * scale, height * scale)
        self._window = pygame.Window(title, self._area.size)
        self._renderer = video.Renderer(self._window, vsync=False)
        self._texture = video.Texture(self._renderer, self._frame_size, streaming=True)
        self._font = pygame.font.Font(None, 8 * scale)

    def show(self, frame: np.ndarray, lines: Sequence[str] = ()) -> None:
        """Draw one RGB frame and present it."""
        surface = pygame.image.frombuffer(frame.tobytes(), self._frame_size, "RGB")
        self._texture.update(surface.convert(32))
        self._renderer.clear()
        self._renderer.blit(self._texture, self._area)
        y = self._area.height
        for line in reversed(lines):
            text = self._font.render(line, True, (255, 255, 255), (0, 0, 0))
            y -= text.get_height()
            texture = video.Texture.from_surface(self._renderer, text)
            self._renderer.blit(texture, text.get_rect(topleft=(0, y)))
        self._renderer.present()
