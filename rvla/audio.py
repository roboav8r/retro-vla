"""Game audio, kept in step with the frame loop."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pygame
from pygame._sdl2 import audio as sdl_audio
from pygame._sdl2.sdl2 import INIT_AUDIO, init_subsystem

from rvla.config import AudioConfig

CHANNELS = 2
_DEVICE_CHUNK = 512  # sample frames per device callback
_MAX_STRETCH = 0.005  # 0.5% pitch change is inaudible
_MAX_FILL = 3.0  # drop old audio past this multiple of the target


class AudioQueue:
    """Thread-safe sample buffer that resamples slightly to hold a target fill level.

    The emulator and the sound card run on different clocks, so a plain buffer would slowly
    run dry or grow. Starts silent, and goes silent again after running dry, until refilled.
    """

    def __init__(self, target: int, volume: float = 1.0) -> None:
        self._target = target
        self._volume = volume
        self._lock = threading.Lock()
        self._last = np.zeros((1, CHANNELS), dtype=np.float32)
        self._phase = 1.0  # read position, where index 0 is the previous chunk's last sample
        self._samples = np.zeros((0, CHANNELS), dtype=np.int16)
        self._playing = False
        self.underruns = 0

    def __len__(self) -> int:
        return len(self._samples)

    def push(self, chunk: np.ndarray) -> None:
        """Add one frame's samples, int16 with shape (n, 2)."""
        if not len(chunk):
            return
        with self._lock:
            error = (self._target - len(self._samples)) / self._target
            step = 1.0 - _MAX_STRETCH * float(np.clip(error, -1, 1))
            source = np.concatenate([self._last, chunk.astype(np.float32)])
            at = np.arange(self._phase, len(source) - 1, step)
            low = at.astype(int)
            fraction = (at - low)[:, None].astype(np.float32)
            out = source[low] * (1 - fraction) + source[low + 1] * fraction
            # The next chunk's index 0 is this chunk's last sample.
            next_at = at[-1] + step if len(at) else self._phase
            self._phase = next_at - (len(source) - 1)
            self._last = source[-1:]
            samples = np.rint(out * self._volume).astype(np.int16)
            self._samples = np.concatenate([self._samples, samples])
            if len(self._samples) > _MAX_FILL * self._target:
                self._samples = self._samples[-self._target :]

    def pull(self, count: int) -> np.ndarray:
        """Take ``count`` samples, padded with silence if needed."""
        out = np.zeros((count, CHANNELS), dtype=np.int16)
        with self._lock:
            if not self._playing:
                if len(self._samples) < self._target:
                    return out
                self._playing = True
            taken = self._samples[:count]
            out[: len(taken)] = taken
            self._samples = self._samples[len(taken) :]
            if len(taken) < count:
                self._playing = False
                self.underruns += 1
        return out

    def clear(self) -> None:
        """Drop everything queued, e.g. on pause or rewind."""
        with self._lock:
            self._samples = self._samples[:0]
            self._playing = False


class AudioPlayer:
    """Plays emulator audio on the default output device."""

    def __init__(self, rate: float, native_fps: float, fps: int, config: AudioConfig) -> None:
        # Frames run at ``fps``, not the console's exact rate, so samples arrive scaled too.
        frequency = round(rate * fps / native_fps)
        self.queue = AudioQueue(round(frequency * config.latency_ms / 1000), config.volume)
        init_subsystem(INIT_AUDIO)
        self._device = sdl_audio.AudioDevice(
            devicename=None,
            iscapture=False,
            frequency=frequency,
            audioformat=sdl_audio.AUDIO_S16,
            numchannels=CHANNELS,
            chunksize=_DEVICE_CHUNK,
            allowed_changes=0,
            callback=self._fill,
        )
        self._device.pause(0)

    def _fill(self, _device: Any, buffer: memoryview) -> None:
        count = len(buffer) // (CHANNELS * 2)
        buffer[:] = self.queue.pull(count).tobytes()

    def close(self) -> None:
        self._device.close()


def open_audio(rate: float, native_fps: float, fps: int, config: AudioConfig) -> AudioPlayer | None:
    """Open the output device, or warn and return None so play can go on without sound."""
    try:
        return AudioPlayer(rate, native_fps, fps, config)
    except (pygame.error, sdl_audio.error) as e:
        print(f"warning: no sound ({e})")
        return None
