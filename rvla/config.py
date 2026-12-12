"""Typed, validated access to the per-game YAML config."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "castlevania4.yaml"


class _Strict(BaseModel):
    # Reject unknown keys so a typo in the YAML fails loudly.
    model_config = ConfigDict(extra="forbid", frozen=True)


class GameInfo(_Strict):
    id: str
    title: str
    rom_sha1: str = Field(pattern=r"^[0-9a-f]{40}$")
    task: str
    fps: int = Field(gt=0)
    frame_size: tuple[int, int]
    default_state: str


class StickConfig(_Strict):
    threshold: float = Field(gt=0, lt=1)
    up_sign: int

    def model_post_init(self, _context: object) -> None:
        if self.up_sign not in (-1, 1):
            raise ValueError("stick.up_sign must be 1 or -1")


class EvalState(_Strict):
    state: str
    label: str
    stage: str
    block: str


class GameConfig(_Strict):
    game: GameInfo
    buttons: list[str]
    button_map: dict[str, str]
    stick: StickConfig
    menu_buttons: list[str]
    controls: dict[str, str]
    ram_vars: list[str]
    eval_states: list[EvalState]

    @property
    def hash(self) -> str:
        """Short content hash, logged with every dataset and checkpoint."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def load_config(path: str | Path = DEFAULT_CONFIG) -> GameConfig:
    """Load and validate a game config."""
    with open(path) as f:
        return GameConfig.model_validate(yaml.safe_load(f))
