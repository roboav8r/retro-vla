"""Shows where the model looks, and what its actions depend on.

Attention is read from the DiT layers in which the planned actions look at the image. It says
where information was read from, not what changed the decision, so ``occlusion_map`` measures
the second thing directly by hiding parts of the image.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from rvla.policy import IMAGE_SIZE, InProcessBackend, sample_actions

if TYPE_CHECKING:
    import torch

_GRAY = 127  # what hidden patches are filled with


class _Recorder:
    """Attention processor that also computes the attention weights."""

    def __init__(self, inner: Any, store: list[torch.Tensor]) -> None:
        self._inner = inner
        self._store = store

    def __call__(self, attn: Any, hidden_states: Any, **kwargs: Any) -> Any:
        query = attn.head_to_batch_dim(attn.to_q(hidden_states))
        key = attn.head_to_batch_dim(attn.to_k(kwargs["encoder_hidden_states"]))
        scores = (query.float() @ key.float().transpose(-1, -2)) * attn.scale
        # Mean over heads and planned actions, leaving one weight per image patch.
        self._store.append(scores.softmax(-1).mean(dim=(0, 1)))
        return self._inner(attn, hidden_states, **kwargs)


@contextlib.contextmanager
def _recording(model: Any) -> Iterator[list[torch.Tensor]]:
    store: list[torch.Tensor] = []
    interleaved = model.model.config.interleave_self_attention
    layers = [
        block.attn1
        for i, block in enumerate(model.model.transformer_blocks)
        if not (interleaved and i % 2 == 1)
    ]
    originals = [layer.processor for layer in layers]
    try:
        for layer, original in zip(layers, originals, strict=True):
            layer.processor = _Recorder(original, store)
        yield store
    finally:
        for layer, original in zip(layers, originals, strict=True):
            layer.processor = original


def _noise(model: Any, seed: int) -> torch.Tensor:
    import torch

    shape = (1, model.action_horizon, model.action_dim)
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).cuda()


def attention_map(backend: InProcessBackend, image: np.ndarray, seed: int = 0) -> np.ndarray:
    """Share of attention per image patch, as a square grid that sums to 1."""
    import torch

    model = backend.loaded.model
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        with _recording(model) as store:
            sample_actions(model, backend.encode(image), _noise(model, seed))
    weights = torch.stack(store).mean(0)
    side = math.isqrt(weights.numel())
    return weights.reshape(side, side).cpu().numpy()


def occlusion_map(
    backend: InProcessBackend, image: np.ndarray, cells: int = 8, seeds: int = 8, steps: int = 2
) -> np.ndarray:
    """How much the planned actions change when each part of the image is hidden.

    One seed gives an unreliable map, so this averages several. Two flow steps are enough to
    rank the cells, and keep it fast (docs/FINDINGS.md).
    """
    import torch

    model = backend.loaded.model
    size = IMAGE_SIZE // cells
    variants = [image]
    for row in range(cells):
        for col in range(cells):
            hidden = image.copy()
            hidden[row * size : (row + 1) * size, col * size : (col + 1) * size] = _GRAY
            variants.append(hidden)
    change = 0.0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        parts = [backend.encode(v) for v in variants]
        data = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        vision = model.encode_images(data["images"])
        for seed in range(seeds):
            noise = _noise(model, seed).expand(len(variants), -1, -1)
            actions = sample_actions(model, data, noise, steps, vision).float()
            change = change + (actions[1:] - actions[:1]).abs().mean(dim=(1, 2)) / seeds
    return change.reshape(cells, cells).cpu().numpy()


def frame_embedding(backend: InProcessBackend, image: np.ndarray) -> np.ndarray:
    """Mean of the vision tower's patch features for one image."""
    import torch

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        features = backend.loaded.model.encode_images(backend.encode(image)["images"])
    return features.float().mean(dim=(0, 1, 2)).cpu().numpy()
