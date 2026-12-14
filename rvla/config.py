"""Typed, validated access to the per-game YAML config."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "castlevania4.yaml"
DEFAULT_PLAY_CONFIG = REPO_ROOT / "configs" / "play.yaml"
DEFAULT_POLICY_CONFIG = REPO_ROOT / "configs" / "policy.yaml"
DEFAULT_CURATION_CONFIG = REPO_ROOT / "configs" / "curation.yaml"
DEFAULT_TRAIN_CONFIG = REPO_ROOT / "configs" / "train.yaml"
DEFAULT_EVAL_CONFIG = REPO_ROOT / "configs" / "eval.yaml"

FrameFit = Literal["stretch", "pillarbox"]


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
    section: int
    source: str


class ProgressConfig(_Strict):
    section_var: str
    position_var: str
    continued_sections: list[int]
    blocks: dict[int, str]


class GameConfig(_Strict):
    game: GameInfo
    buttons: list[str]
    button_map: dict[str, str]
    stick: StickConfig
    menu_buttons: list[str]
    controls: dict[str, str]
    ram_vars: list[str]
    progress: ProgressConfig
    eval_normalize: dict[str, int]
    eval_states: list[EvalState]
    coach_states: list[str]

    def block_label(self, ram: dict[str, int]) -> str:
        """On-screen stage-block for the current RAM values, or "?" if not mapped yet."""
        return self.progress.blocks.get(ram[self.progress.section_var], "?")

    @property
    def hash(self) -> str:
        """Short content hash, logged with every dataset and checkpoint."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def load_config(path: str | Path = DEFAULT_CONFIG) -> GameConfig:
    """Load and validate a game config."""
    with open(path) as f:
        return GameConfig.model_validate(yaml.safe_load(f))


class PadConfig(_Strict):
    deadzone: float = Field(ge=0, lt=1)
    takeover_deadzone: float = Field(gt=0, lt=1)
    flag_button: str
    flag_chord: list[str]


class WindowConfig(_Strict):
    scale: int = Field(ge=1)


class AudioConfig(_Strict):
    volume: float = Field(ge=0, le=1)
    latency_ms: float = Field(gt=0)


class RecordConfig(_Strict):
    data_dir: Path
    crf: int = Field(ge=0, le=51)
    keyframe_every: int = Field(ge=1)
    preset: str
    min_free_gb: float = Field(ge=0)

    @property
    def root(self) -> Path:
        """Where datasets live. Relative paths are taken from the repo root."""
        return REPO_ROOT / self.data_dir


class RewindConfig(_Strict):
    snapshot_every: int = Field(ge=1)
    buffer_seconds: float = Field(gt=0)
    default_seconds: float = Field(ge=0)
    repeat_delay: float = Field(gt=0)
    repeat_every: float = Field(gt=0)
    reasons: list[str]


class CoachConfig(_Strict):
    speed: float = Field(gt=0, le=1)
    handback_button: str
    handback_idle_frames: int = Field(ge=1)
    failure_lead_seconds: float = Field(ge=0)


class HotkeyConfig(_Strict):
    quit: str
    pause: str
    save_state: str
    mark_bad_episode: str
    reset: str
    next_start: str


class PlayConfig(_Strict):
    pad: PadConfig
    window: WindowConfig
    audio: AudioConfig
    record: RecordConfig
    rewind: RewindConfig
    coach: CoachConfig
    keyboard: dict[str, str]
    hotkeys: HotkeyConfig


def load_play_config(path: str | Path = DEFAULT_PLAY_CONFIG) -> PlayConfig:
    """Load and validate the input, window and correction settings."""
    with open(path) as f:
        return PlayConfig.model_validate(yaml.safe_load(f))


class BaseCheckpoint(_Strict):
    repo: str
    file: str
    revision: str


class PolicyConfig(_Strict):
    base_checkpoint: BaseCheckpoint
    frame_fit: FrameFit
    exec_offset: int = Field(ge=0)
    replan_every: int = Field(ge=1)
    on_empty: Literal["noop", "hold"]
    seed: int = Field(ge=0)
    min_free_vram_gb: float = Field(ge=0)
    port: int = Field(gt=0, lt=65536)


def load_policy_config(path: str | Path = DEFAULT_POLICY_CONFIG) -> PolicyConfig:
    """Load and validate the model and action timing settings."""
    with open(path) as f:
        return PolicyConfig.model_validate(yaml.safe_load(f))


class SplitConfig(_Strict):
    sources: list[str]
    exclude_labels: list[str]
    exclude_tags: list[str]
    good_tag: str
    min_frames: int = Field(ge=1)
    val_prefix: str = Field(min_length=1)
    val_fraction: float = Field(ge=0, lt=1)
    seed: int


class CurationConfig(_Strict):
    clip_scale: int = Field(ge=1)
    idle_seconds: float = Field(gt=0)
    death_lead_seconds: float = Field(ge=0)
    map_every: int = Field(ge=1)
    embedding_every: int = Field(ge=1)
    split: SplitConfig


def load_curation_config(path: str | Path = DEFAULT_CURATION_CONFIG) -> CurationConfig:
    """Load and validate the FiftyOne and split settings."""
    with open(path) as f:
        return CurationConfig.model_validate(yaml.safe_load(f))


class TrainDataConfig(_Strict):
    directions: Literal["stick", "dpad"]
    min_active: float = Field(ge=0, le=1)
    correction_weight: float = Field(gt=0)
    shift_px: int = Field(ge=0)
    workers: int = Field(ge=0)


class OptimConfig(_Strict):
    steps: int = Field(ge=1)
    micro_batch: int = Field(ge=1)
    accumulate: int = Field(ge=1)
    lr: float = Field(gt=0)
    warmup_steps: int = Field(ge=0)
    weight_decay: float = Field(ge=0)
    grad_clip: float = Field(gt=0)
    vision_layers: int = Field(ge=0)
    vision_lr: float = Field(gt=0)
    grad_checkpointing: bool


class ValidationConfig(_Strict):
    every: int = Field(ge=1)
    chunks: int = Field(ge=1)
    play_chunks: int = Field(ge=1)


class TrainConfig(_Strict):
    data: TrainDataConfig
    optim: OptimConfig
    validation: ValidationConfig
    seed: int = Field(ge=0)
    min_free_vram_gb: float = Field(ge=0)
    min_free_disk_gb: float = Field(ge=0)


def load_train_config(path: str | Path = DEFAULT_TRAIN_CONFIG) -> TrainConfig:
    """Load and validate the fine-tuning settings."""
    with open(path) as f:
        return TrainConfig.model_validate(yaml.safe_load(f))


class EvalConfig(_Strict):
    frames: int = Field(ge=1)
    episodes: int = Field(ge=1)
    min_free_disk_gb: float = Field(ge=0)
    human_radius: int = Field(ge=0)


def load_eval_config(path: str | Path = DEFAULT_EVAL_CONFIG) -> EvalConfig:
    """Load and validate the evaluation settings."""
    with open(path) as f:
        return EvalConfig.model_validate(yaml.safe_load(f))
