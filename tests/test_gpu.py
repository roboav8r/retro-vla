import pytest

from rvla import gpu


def test_only_one_program_gets_the_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "LOCK_PATH", tmp_path / "gpu.lock")
    monkeypatch.setattr(gpu, "_require_free_vram", lambda *_: None)
    lease = gpu.GpuLease("training", 1)
    with pytest.raises(gpu.GpuBusyError, match="in use by training"):
        gpu.GpuLease("inference", 1)
    lease.close()
    gpu.GpuLease("inference", 1).close()
