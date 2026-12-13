"""Loads NitroGen checkpoints and turns frames into action chunks.

A chunk is an array of shape ``(horizon, 25)`` in the layout of ``rvla.actions``. Two
backends produce them: ``InProcessBackend`` runs the model here, ``RemoteBackend`` asks a
server (``rvla.serve``, or NitroGen's own ``scripts/serve.py``).
"""

from __future__ import annotations

import contextlib
import pickle
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol
from unittest import mock

import cv2
import numpy as np

from rvla.actions import join_action
from rvla.config import BaseCheckpoint, FrameFit, PolicyConfig
from rvla.gpu import GpuLease

if TYPE_CHECKING:
    import torch
    from nitrogen.cfg import CkptConfig
    from nitrogen.flow_matching_transformer.nitrogen import NitroGen
    from nitrogen.mm_tokenizers import NitrogenTokenizer

IMAGE_SIZE = 256  # NitroGen's play.py squashes every frame to this square
_PILLARBOX_ASPECT = 16 / 9  # the shape of the videos it was trained on
_CONSOLE_ASPECT = 4 / 3  # how the game looked on a TV
_REMOTE_TIMEOUT_MS = 30_000


def resolve_checkpoint(path: str | Path | None, base: BaseCheckpoint) -> Path:
    """Return a checkpoint path, defaulting to the downloaded base model. Never downloads."""
    if path is not None:
        if not Path(path).is_file():
            raise FileNotFoundError(f"no checkpoint at {path}")
        return Path(path)
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return Path(
            hf_hub_download(base.repo, base.file, revision=base.revision, local_files_only=True)
        )
    except LocalEntryNotFoundError:
        raise FileNotFoundError(
            f"{base.file} is not downloaded. Run: hf download {base.repo} {base.file} "
            f"--revision {base.revision}"
        ) from None


def prepare_frame(frame: np.ndarray, fit: FrameFit) -> np.ndarray:
    """Resize a raw frame to the model's input size. Training must use this too."""
    if fit == "pillarbox":
        height = frame.shape[0]
        width = round(height * _CONSOLE_ASPECT)
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
        pad = round(height * _PILLARBOX_ASPECT) - width
        frame = np.pad(frame, ((0, 0), (pad // 2, pad - pad // 2), (0, 0)))
    return cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)


@dataclass
class LoadedModel:
    model: NitroGen
    tokenizer: NitrogenTokenizer
    image_processor: Any
    ckpt_config: CkptConfig


@contextlib.contextmanager
def _vision_tower_from_config() -> Iterator[None]:
    """Stop NitroGen downloading SigLIP weights that the checkpoint replaces anyway."""
    from nitrogen.flow_matching_transformer import nitrogen
    from transformers import SiglipVisionConfig, SiglipVisionModel

    class FromConfig:
        @staticmethod
        def from_pretrained(name: str) -> SiglipVisionModel:
            return SiglipVisionModel(SiglipVisionConfig.from_pretrained(name))

    with mock.patch.object(nitrogen, "SiglipVisionModel", FromConfig):
        yield


def load_model(path: Path, device: str = "cuda") -> LoadedModel:
    """Load a checkpoint in NitroGen's format, without prompts and in eval mode."""
    import torch
    from nitrogen.cfg import CkptConfig
    from nitrogen.flow_matching_transformer.nitrogen import NitroGen
    from nitrogen.mm_tokenizers import NitrogenTokenizer
    from transformers import AutoImageProcessor

    # weights_only refuses to run code hidden in a checkpoint.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    ckpt_config = CkptConfig.model_validate(checkpoint["ckpt_config"])
    if ckpt_config.tokenizer_cfg.game_mapping_cfg is not None:
        raise NotImplementedError("game-conditioned checkpoints are not supported")
    ckpt_config.tokenizer_cfg.training = False
    tokenizer = NitrogenTokenizer(ckpt_config.tokenizer_cfg)
    with _vision_tower_from_config(), contextlib.redirect_stdout(None):
        model = NitroGen(config=ckpt_config.model_cfg)
    model.load_state_dict(checkpoint["model"])
    model.eval().to(device)
    processor = AutoImageProcessor.from_pretrained(ckpt_config.model_cfg.vision_encoder_name)
    return LoadedModel(model, tokenizer, processor, ckpt_config)


def sample_actions(
    model: NitroGen,
    data: dict[str, Any],
    noise: torch.Tensor,
    steps: int | None = None,
    vision: torch.Tensor | None = None,
) -> torch.Tensor:
    """``NitroGen.get_action`` with the noise passed in and the image encoded only once.

    Upstream reruns the vision-language layers at each flow step although their input never
    changes. ``tests/test_policy.py`` checks that the results are identical. ``vision`` takes
    image features that are already encoded.
    """
    import torch

    steps = steps or model.num_inference_timesteps
    embodiment = data["embodiment_id"]
    actions = noise
    if vision is None:
        vision = model.encode_images(data["images"])
    vl_embs = None
    for i in range(steps):
        t = int(i / steps * model.num_timestep_buckets)
        times = torch.full((actions.shape[0],), t, device=actions.device)
        features = model.action_encoder(actions, times.float(), embodiment)
        raw_vl, sa_embs = model.prepare_input_embs(
            data["vl_token_ids"], data["sa_token_ids"], vision, features, data["dropped_images"]
        )
        if vl_embs is None:
            vl_embs = model.vl_self_attention_model(raw_vl)
        output = model.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=data["vl_attn_mask"],
            timestep=times.long(),
        )
        velocity = model.action_decoder(output, embodiment)[:, -actions.shape[1] :]
        actions = actions + velocity / steps
    return actions


class PolicyBackend(Protocol):
    """Anything that plans a chunk of actions from one raw frame."""

    def predict(self, frame: np.ndarray, seed: int) -> np.ndarray: ...

    def close(self) -> None: ...


class InProcessBackend:
    """Runs the model in this process."""

    def __init__(self, config: PolicyConfig, checkpoint: Path) -> None:
        self._fit = config.frame_fit
        self.checkpoint = checkpoint
        self._lease = GpuLease("inference", config.min_free_vram_gb)
        try:
            self.loaded = load_model(checkpoint)
            self.predict(np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8), seed=0)  # warm up
        except BaseException:
            self._lease.close()
            raise

    def predict(self, frame: np.ndarray, seed: int) -> np.ndarray:
        """Plan a chunk. The same frame and seed give the same chunk."""
        return self.predict_prepared(self.prepare(frame), seed)

    def prepare(self, frame: np.ndarray) -> np.ndarray:
        """Resize a raw frame the way this model is run."""
        return prepare_frame(frame, self._fit)

    def predict_prepared(self, image: np.ndarray, seed: int) -> np.ndarray:
        """Plan from an image that is already the model's input size."""
        import torch

        model = self.loaded.model
        shape = (1, model.action_horizon, model.action_dim)
        noise = torch.randn(shape, generator=torch.Generator().manual_seed(seed)).cuda()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            actions = sample_actions(model, self.encode(image), noise)
            decoded = self.loaded.tokenizer.decode({"action_tensor": actions})
        parts = (decoded[key][0].float().cpu().numpy() for key in ("buttons", "j_left", "j_right"))
        return join_action(*parts)

    def encode(self, image: np.ndarray) -> dict[str, Any]:
        """Build the model's input batch from one prepared image."""
        import torch

        # Channels last is stated because it cannot be guessed for every image.
        pixels = self.loaded.image_processor(
            [image], return_tensors="pt", input_data_format="channels_last"
        )["pixel_values"]
        encoded = self.loaded.tokenizer.encode(
            {"frames": pixels, "dropped_frames": torch.zeros(1, dtype=torch.bool), "game": None}
        )
        keys = (
            "images", "dropped_images", "vl_token_ids", "sa_token_ids", "vl_attn_mask",
            "embodiment_id", "game_ids",
        )  # fmt: skip
        return {key: torch.as_tensor(encoded[key])[None].cuda() for key in keys}

    def close(self) -> None:
        import torch

        del self.loaded
        torch.cuda.empty_cache()
        self._lease.close()


class RemoteBackend:
    """Asks a model server on this machine. ``submit`` and ``poll`` do not block.

    Speaks NitroGen's protocol (pickles over ZeroMQ) plus a ``seed``, which NitroGen's own
    server ignores. Pickle is only safe because both ends are ours and on localhost.
    """

    def __init__(self, config: PolicyConfig) -> None:
        import zmq

        self._fit = config.frame_fit
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.REQ)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.RCVTIMEO, _REMOTE_TIMEOUT_MS)
        self._socket.connect(f"tcp://127.0.0.1:{config.port}")
        self._waiting = False

    def submit(self, frame: np.ndarray, seed: int) -> None:
        """Send a frame. Only one request may be in flight."""
        self._send({"type": "predict", "image": prepare_frame(frame, self._fit), "seed": seed})

    def poll(self) -> np.ndarray | None:
        """Return the chunk for the submitted frame if it is ready."""
        if not self._socket.poll(0):
            return None
        return self._receive_chunk()

    def predict(self, frame: np.ndarray, seed: int) -> np.ndarray:
        self.submit(frame, seed)
        return self._receive_chunk()

    def info(self) -> dict[str, Any]:
        """Facts about the model being served."""
        self._send({"type": "info"})
        return self._receive()["info"]

    def close(self) -> None:
        self._socket.close()
        self._context.term()

    def _send(self, request: dict[str, Any]) -> None:
        if self._waiting:
            raise RuntimeError("a request is already in flight")
        self._socket.send(pickle.dumps(request))
        self._waiting = True

    def _receive(self) -> dict[str, Any]:
        import zmq

        try:
            response = pickle.loads(self._socket.recv())
        except zmq.Again:
            raise TimeoutError("the model server did not answer") from None
        self._waiting = False
        if response["status"] != "ok":
            raise RuntimeError(f"model server: {response.get('message', 'unknown error')}")
        return response

    def _receive_chunk(self) -> np.ndarray:
        pred = self._receive()["pred"]
        return join_action(pred["buttons"], pred["j_left"], pred["j_right"])
