"""Fine-tunes NitroGen. Checkpoints load in NitroGen's own ``serve.py``."""

from __future__ import annotations

import functools
import json
import math
import random
import shutil
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from rvla.actions import ActionMapper, join_action
from rvla.config import GameConfig, OptimConfig, PolicyConfig, TrainConfig
from rvla.gpu import GpuLease
from rvla.policy import LoadedModel, load_model, sample_actions
from rvla.provenance import git_commit
from rvla.train.dataset import ChunkDataset, SplitFile

if TYPE_CHECKING:
    from nitrogen.flow_matching_transformer.nitrogen import NitroGen

_VAL_BATCH = 64
_LOG_EVERY = 10


def select_parameters(model: NitroGen, optim: OptimConfig) -> list[dict[str, Any]]:
    """Freeze the vision tower, except its last layers in stage 2. Returns optimizer groups."""
    model.requires_grad_(True)
    model.vision_encoder.requires_grad_(False)
    vision = []
    if optim.vision_layers:
        unfrozen = [
            *model.vision_encoder.encoder.layers[-optim.vision_layers :],
            model.vision_encoder.post_layernorm,
        ]
        vision = [p for module in unfrozen for p in module.requires_grad_(True).parameters()]
    chosen = {id(p) for p in vision}
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in chosen]
    groups = [{"params": rest, "lr": optim.lr}]
    if vision:
        groups.append({"params": vision, "lr": optim.vision_lr})
    return groups


def enable_checkpointing(model: NitroGen) -> None:
    """Recompute blocks in the backward pass. NitroGen has a flag for this that does nothing."""
    blocks = [*model.model.transformer_blocks, *model.vl_self_attention_model.transformer_blocks]
    blocks += [
        layer
        for layer in model.vision_encoder.encoder.layers
        if any(p.requires_grad for p in layer.parameters())
    ]
    for block in blocks:
        block.forward = functools.partial(checkpoint, block.forward, use_reentrant=False)


def learning_rate_scale(step: int, optim: OptimConfig) -> float:
    """Linear warm-up, then a cosine down to a tenth."""
    if step < optim.warmup_steps:
        return (step + 1) / optim.warmup_steps
    done = (step - optim.warmup_steps) / max(optim.steps - optim.warmup_steps, 1)
    return 0.1 + 0.45 * (1 + math.cos(math.pi * done))


def to_batch(
    samples: dict[str, torch.Tensor],
    processor: Any,
    shift_px: int = 0,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Move samples to the GPU and normalize the images as NitroGen's image processor does."""
    batch = {key: value.cuda(non_blocking=True) for key, value in samples.items()}
    images = batch["images"].float() * processor.rescale_factor
    mean, std = (
        torch.tensor(v, device="cuda").view(3, 1, 1)
        for v in (processor.image_mean, processor.image_std)
    )
    images = (images - mean) / std
    if shift_px:
        images = _random_shift(images, shift_px, generator)
    batch["images"] = images
    return batch


def _random_shift(
    images: torch.Tensor, pixels: int, generator: torch.Generator | None
) -> torch.Tensor:
    """Move every image a few pixels, repeating its border."""
    size = images.shape[-1]
    padded = torch.nn.functional.pad(images.flatten(0, 1), (pixels,) * 4, mode="replicate")
    offsets = torch.randint(0, 2 * pixels + 1, (len(padded), 2), generator=generator).tolist()
    moved = [im[:, y : y + size, x : x + size] for im, (y, x) in zip(padded, offsets, strict=True)]
    return torch.stack(moved).view_as(images)


@dataclass
class PlayScore:
    """How well planned chunks match what the person pressed, as the emulator would see it."""

    f1: dict[str, float]
    match: float  # share of frames where every button is right

    @property
    def mean_f1(self) -> float:
        return float(np.mean(list(self.f1.values()))) if self.f1 else 0.0


def score_play(predicted: np.ndarray, actual: np.ndarray, names: list[str]) -> PlayScore:
    """Compare emulator button arrays of shape ``(n, buttons)``."""
    f1 = {}
    for i, name in enumerate(names):
        p, a = predicted[:, i] > 0, actual[:, i] > 0
        if a.any():
            f1[name] = float(2 * (p & a).sum() / (p.sum() + a.sum()))
    return PlayScore(f1, float((predicted == actual).all(axis=1).mean()))


class Validator:
    """Scores the model on fixed frames with fixed noise."""

    def __init__(
        self, dataset: ChunkDataset, loaded: LoadedModel, config: GameConfig, train: TrainConfig
    ) -> None:
        rng = np.random.default_rng(train.seed)
        chunks = min(train.validation.chunks, len(dataset))
        self._picked = np.sort(rng.choice(len(dataset), chunks, replace=False)).tolist()
        play = min(train.validation.play_chunks, chunks)
        self._play = np.sort(rng.choice(chunks, play, replace=False))
        self._dataset, self._loaded, self._seed = dataset, loaded, train.seed
        self._workers = train.data.workers
        self._mapper = ActionMapper(config)
        self._names = list(config.buttons)

    def run(self) -> tuple[float, PlayScore]:
        """Returns the flow-matching loss and the comparison with the person."""
        model = self._loaded.model
        loader = DataLoader(
            Subset(self._dataset, self._picked), _VAL_BATCH, num_workers=self._workers
        )
        was_training = model.training
        model.eval()
        losses, predicted, actual = [], [], []
        play = set(self._play.tolist())
        seen = 0
        # fork_rng: NitroGen draws its noise from the global generators.
        with (
            torch.random.fork_rng(devices=[0]),
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            torch.manual_seed(self._seed)
            for samples in loader:
                batch = to_batch(samples, self._loaded.image_processor)
                size = len(batch["images"])
                losses.append((model(batch)["loss"].item(), size))
                rows = [i for i in range(size) if seen + i in play]
                seen += size
                if rows:
                    part = {key: value[rows] for key, value in batch.items()}
                    plans = sample_actions(model, part, torch.randn_like(part["actions"]))
                    predicted.append(self._to_emulator(plans))
                    actual.append(self._to_emulator(part["actions"]))
        model.train(was_training)
        loss = sum(value * n for value, n in losses) / sum(n for _, n in losses)
        score = score_play(np.concatenate(predicted), np.concatenate(actual), self._names)
        return loss, score

    def _to_emulator(self, packed: torch.Tensor) -> np.ndarray:
        decoded = self._loaded.tokenizer.decode({"action_tensor": packed})
        parts = (decoded[k].float().cpu().numpy() for k in ("buttons", "j_left", "j_right"))
        actions = join_action(*parts).reshape(-1, packed.shape[-1])
        return np.stack(
            [self._mapper.to_emulator(self._mapper.sanitize(a, allow_menu=False)) for a in actions]
        )


def save_checkpoint(path: Path, model: NitroGen, ckpt_config: dict[str, Any]) -> None:
    """Write NitroGen's format. Goes through a temporary file, so a crash cannot ruin it."""
    partial = path.with_suffix(".partial")
    torch.save({"ckpt_config": ckpt_config, "model": model.state_dict()}, partial)
    partial.replace(path)


def _batches(loader: DataLoader) -> Iterator[dict[str, torch.Tensor]]:
    while True:
        yield from loader


def finetune(
    run_dir: Path,
    init: Path,
    train_split: SplitFile,
    val_split: SplitFile | None,
    config: GameConfig,
    policy: PolicyConfig,
    train: TrainConfig,
) -> dict[str, Any]:
    """Train from a checkpoint. Writes ``best.pt``, ``last.pt``, ``run.json`` and TensorBoard logs.

    ``best.pt`` has the lowest validation loss. Without a validation split only ``last.pt``
    is written.
    """
    from bitsandbytes.optim import AdamW8bit
    from torch.utils.tensorboard import SummaryWriter

    run_dir.mkdir(parents=True)
    free_gb = shutil.disk_usage(run_dir).free / 1e9
    if free_gb < train.min_free_disk_gb:
        raise RuntimeError(f"only {free_gb:.1f} GB of disk free, need {train.min_free_disk_gb} GB")
    optim = train.optim
    lease = GpuLease("training", train.min_free_vram_gb)
    writer = SummaryWriter(run_dir)
    try:
        random.seed(train.seed)
        np.random.seed(train.seed)
        torch.manual_seed(train.seed)
        sampling = torch.Generator().manual_seed(train.seed)

        commit = git_commit()
        ckpt_config = torch.load(init, map_location="cpu", weights_only=True, mmap=True)[
            "ckpt_config"
        ]
        # The format has no room for extra keys, so the name carries where it came from.
        ckpt_config["experiment_name"] = (
            f"retro-vla {run_dir.name} config={config.hash} git={commit}"
        )
        loaded = load_model(init)
        loaded.tokenizer.train()
        model, processor = loaded.model, loaded.image_processor

        def dataset(split: SplitFile) -> ChunkDataset:
            return ChunkDataset(
                split, config, train.data, loaded.tokenizer, policy.frame_fit, policy.exec_offset
            )

        data = dataset(train_split)
        validator = Validator(dataset(val_split), loaded, config, train) if val_split else None
        sampler = WeightedRandomSampler(
            torch.from_numpy(data.weights), optim.steps * optim.accumulate * optim.micro_batch,
            generator=sampling,
        )  # fmt: skip
        loader = DataLoader(
            data, optim.micro_batch, sampler=sampler, num_workers=train.data.workers,
            pin_memory=True, drop_last=True, persistent_workers=train.data.workers > 0,
        )  # fmt: skip
        groups = select_parameters(model, optim)
        if optim.grad_checkpointing:
            enable_checkpointing(model)
        trainable = [p for group in groups for p in group["params"]]
        optimizer = AdamW8bit(groups, weight_decay=optim.weight_decay)
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: learning_rate_scale(step, optim)
        )
        record: dict[str, Any] = {
            "init": str(init),
            "git_commit": commit,
            "config_hash": config.hash,
            "train": train.model_dump(mode="json"),
            "policy": policy.model_dump(mode="json"),
            "train_split": train_split.content,
            "val_split": val_split.content if val_split else None,
            "train_chunks": len(data),
            "trainable_parameters": sum(p.numel() for p in trainable),
            "validation": [],
        }
        print(
            f"{len(data):,} training chunks, {record['trainable_parameters'] / 1e6:.0f}M "
            f"trainable parameters, {optim.steps} steps of {optim.micro_batch * optim.accumulate}"
        )

        best = math.inf

        def validate(step: int) -> None:
            nonlocal best
            if validator is None:
                return
            loss, score = validator.run()
            writer.add_scalar("val/loss", loss, step)
            writer.add_scalar("val/mean_f1", score.mean_f1, step)
            writer.add_scalar("val/match", score.match, step)
            for name, value in score.f1.items():
                writer.add_scalar(f"val_f1/{name}", value, step)
            record["validation"].append(
                {"step": step, "loss": loss, "match": score.match, "f1": score.f1}
            )
            print(
                f"step {step}: val loss {loss:.4f}, mean F1 {score.mean_f1:.3f}, "
                f"exact match {score.match:.3f}"
            )
            if step and loss < best:
                best = loss
                record["best_step"] = step
                save_checkpoint(run_dir / "best.pt", model, ckpt_config)
            (run_dir / "run.json").write_text(json.dumps(record, indent=1))

        validate(0)
        model.train()
        batches = _batches(loader)
        started = time.monotonic()
        recent: list[torch.Tensor] = []
        for step in range(1, optim.steps + 1):
            for _ in range(optim.accumulate):
                batch = to_batch(next(batches), processor, train.data.shift_px, sampling)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(batch)["loss"] / optim.accumulate
                loss.backward()
                recent.append(loss.detach() * optim.accumulate)
            norm = torch.nn.utils.clip_grad_norm_(trainable, optim.grad_clip)
            if not torch.isfinite(norm):
                raise RuntimeError(f"gradients are not finite at step {step}")
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            if step % _LOG_EVERY == 0:
                mean = torch.stack(recent).mean().item()
                recent.clear()
                writer.add_scalar("train/loss", mean, step)
                writer.add_scalar("train/grad_norm", norm.item(), step)
                writer.add_scalar("train/lr", schedule.get_last_lr()[0], step)
                if step % (10 * _LOG_EVERY) == 0:
                    rate = step / (time.monotonic() - started)
                    print(f"step {step}: train loss {mean:.4f}, {rate:.2f} steps/s")
            if step % train.validation.every == 0 or step == optim.steps:
                validate(step)
        record["minutes"] = (time.monotonic() - started) / 60
        record["peak_vram_gb"] = torch.cuda.max_memory_reserved() / 1e9
        save_checkpoint(run_dir / "last.pt", model, ckpt_config)
        (run_dir / "run.json").write_text(json.dumps(record, indent=1))
        return record
    finally:
        writer.close()
        lease.close()
