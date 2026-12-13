"""stable-retro wrapper: custom integration, exact state save/restore, RAM variables."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import stable_retro as retro

from rvla.config import REPO_ROOT, GameConfig

INTEGRATIONS_DIR = REPO_ROOT / "integrations"


def register_integrations() -> None:
    """Make our integrations visible to stable-retro. Safe to call repeatedly."""
    path = str(INTEGRATIONS_DIR)
    retro.data.Integrations._init()
    if path not in retro.data.Integrations.CUSTOM_PATHS:
        retro.data.Integrations.add_custom_path(path)


class GameEnv:
    """One game, stepped one frame at a time with emulator button vectors.

    Only one instance may exist per process (an emulator core limitation).
    """

    def __init__(
        self, config: GameConfig, state: str | None = None, record_dir: str | Path | None = None
    ) -> None:
        register_integrations()
        self.config = config
        self.state_name = state or config.game.default_state
        if record_dir is not None:
            Path(record_dir).mkdir(parents=True, exist_ok=True)
        self._env = retro.make(
            config.game.id,
            state=self.state_name,
            inttype=retro.data.Integrations.ALL,
            # FILTERED (the default) silently drops START and SELECT.
            use_restricted_actions=retro.Actions.ALL,
            render_mode="rgb_array",
            record=str(record_dir) if record_dir is not None else False,
        )
        if list(self._env.buttons) != list(config.buttons):
            self.close()
            raise RuntimeError(f"core buttons {self._env.buttons} != config {config.buttons}")

    def reset(self) -> tuple[np.ndarray, dict[str, int]]:
        """Load the start state. Note that this advances the emulator by one frame."""
        obs, _ = self._env.reset()
        return self._check_frame(obs), self.read_ram_vars()

    def step(self, buttons: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, int]]:
        """Advance one frame. Returns (frame, reward, done, RAM variables)."""
        obs, reward, terminated, truncated, info = self._env.step(buttons)
        return self._check_frame(obs), float(reward), terminated or truncated, self._select(info)

    def read_ram_vars(self) -> dict[str, int]:
        """Current values of the RAM variables named in the config."""
        return self._select(self._env.data.lookup_all())

    @property
    def audio_rate(self) -> float:
        """Audio sample rate at the console's native speed."""
        return self._env.em.get_audio_rate()

    @property
    def native_fps(self) -> float:
        """The console's exact frame rate (about 60.1 on SNES)."""
        return self._env.em.get_screen_rate()

    def get_audio(self) -> np.ndarray:
        """Samples from the last frame, int16 with shape (n, 2). ``n`` varies."""
        return self._env.em.get_audio()

    def load_state(self, name: str) -> tuple[np.ndarray, dict[str, int]]:
        """Make a named state the start state and reset to it."""
        self._env.load_state(name, retro.data.Integrations.ALL)
        self.state_name = name
        return self.reset()

    def set_ram_var(self, name: str, value: int) -> None:
        """Write a RAM variable defined in data.json."""
        self._env.data.set_value(name, value)

    def read_memory(self) -> np.ndarray:
        """Copy of the console's main work RAM, for address searches."""
        blocks = self._env.data.memory.blocks
        return np.frombuffer(blocks[self.memory_base], dtype=np.uint8).copy()

    @property
    def memory_base(self) -> int:
        """Address of the start of work RAM: the largest block the core exposes."""
        blocks = self._env.data.memory.blocks
        return max(blocks, key=lambda base: len(blocks[base]))

    def get_state(self) -> bytes:
        """Snapshot the emulator."""
        return self._env.em.get_state()

    def set_state(self, state: bytes) -> None:
        """Restore a snapshot without advancing. The next ``step`` yields a fresh frame."""
        self._env.em.set_state(state)
        # reset() clears the reward baseline, so the jump back is not scored.
        self._env.data.reset()
        self._env.data.update_ram()

    def save_state_file(self, name: str, state: bytes | None = None) -> Path:
        """Write a snapshot as a reusable ``.state`` file. Refuses to overwrite."""
        path = INTEGRATIONS_DIR / self.config.game.id / f"{name}.state"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "xb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
            f.write(self.get_state() if state is None else state)
        return path

    def close(self) -> None:
        self._env.close()

    def _select(self, info: dict) -> dict[str, int]:
        missing = [v for v in self.config.ram_vars if v not in info]
        if missing:
            raise KeyError(f"RAM variables missing from data.json: {missing}")
        return {v: int(info[v]) for v in self.config.ram_vars}

    def _check_frame(self, obs: np.ndarray) -> np.ndarray:
        expected = (*self.config.game.frame_size, 3)
        if obs.shape != expected:
            raise RuntimeError(f"frame shape {obs.shape} != {expected} from config")
        return obs
