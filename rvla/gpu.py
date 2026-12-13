"""Keeps training and inference from sharing the GPU."""

from __future__ import annotations

import fcntl
import os
from typing import IO

from rvla.config import REPO_ROOT

LOCK_PATH = REPO_ROOT / "runs" / ".gpu.lock"


class GpuBusyError(RuntimeError):
    """The GPU is in use, or does not have enough free memory."""


class GpuLease:
    """Exclusive claim on the GPU among this repo's programs. Released on close or exit."""

    def __init__(self, purpose: str, min_free_gb: float) -> None:
        LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._file: IO[str] = open(LOCK_PATH, "a+")  # noqa: SIM115 - held until close()
        try:
            fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._file.seek(0)
            holder = self._file.read().strip() or "another program"
            self._file.close()
            raise GpuBusyError(
                f"cannot start {purpose}: the GPU is in use by {holder}. Stop it first."
            ) from None
        self._file.truncate(0)
        self._file.write(f"{purpose} (pid {os.getpid()})")
        self._file.flush()
        try:
            _require_free_vram(purpose, min_free_gb)
        except GpuBusyError:
            self.close()
            raise

    def close(self) -> None:
        self._file.close()


def _require_free_vram(purpose: str, min_free_gb: float) -> None:
    import torch

    if not torch.cuda.is_available():
        raise GpuBusyError(f"cannot start {purpose}: no CUDA GPU found")
    free, total = torch.cuda.mem_get_info()
    if free < min_free_gb * 1e9:
        raise GpuBusyError(
            f"cannot start {purpose}: {free / 1e9:.1f} of {total / 1e9:.1f} GB of GPU memory is "
            f"free, need {min_free_gb} GB. Close other GPU programs (see nvidia-smi)."
        )
