"""Model server for real-time play: ``python -m rvla.serve [--ckpt PATH]``.

Same protocol as NitroGen's ``scripts/serve.py``, plus a ``seed`` per request. That script
listens on every network interface and unpickles whatever arrives; this one is localhost only.
"""

from __future__ import annotations

import argparse
import contextlib
import multiprocessing as mp
import pickle
import signal
import traceback
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rvla.actions import split_action
from rvla.config import DEFAULT_POLICY_CONFIG, PolicyConfig, load_policy_config
from rvla.gpu import GpuBusyError
from rvla.policy import InProcessBackend, resolve_checkpoint

_POLL_MS = 100
_START_TIMEOUT = 180.0


class ServerStartError(RuntimeError):
    """The model server failed before it could answer requests."""


def serve(config: PolicyConfig, checkpoint: Path, ready: Any = None) -> None:
    """Load the model and answer requests until interrupted or the parent process dies."""
    import zmq

    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.setsockopt(zmq.LINGER, 0)
    socket.bind(f"tcp://127.0.0.1:{config.port}")  # before loading, so a taken port fails fast
    backend = InProcessBackend(config, checkpoint)
    parent = mp.parent_process()
    if ready is not None:
        ready.put(None)
    try:
        while parent is None or parent.is_alive():
            if socket.poll(_POLL_MS):
                request = pickle.loads(socket.recv())
                try:
                    response = _answer(backend, request)
                except Exception as error:
                    traceback.print_exc()
                    response = {"status": "error", "message": repr(error)}
                socket.send(pickle.dumps(response))
    finally:
        backend.close()
        socket.close()
        context.term()


def _answer(backend: InProcessBackend, request: dict[str, Any]) -> dict[str, Any]:
    import torch

    match request["type"]:
        case "predict":
            chunk = backend.predict_prepared(request["image"], request.get("seed", 0))
            buttons, j_left, j_right = split_action(chunk)
            return {
                "status": "ok",
                "pred": {"buttons": buttons, "j_left": j_left, "j_right": j_right},
            }
        case "info":
            return {
                "status": "ok",
                "info": {
                    "ckpt_path": str(backend.checkpoint),
                    "action_downsample_ratio": 1,
                    "peak_vram_gb": torch.cuda.max_memory_reserved() / 1e9,
                },
            }
        case "reset":
            return {"status": "ok"}  # one context frame, so there is nothing to forget
        case other:
            return {"status": "error", "message": f"unknown request type: {other}"}


def _server_main(config: PolicyConfig, checkpoint: Path, ready: Any) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent decides when to stop
    try:
        serve(config, checkpoint, ready)
    except GpuBusyError as error:
        ready.put(str(error))
    except Exception as error:
        traceback.print_exc()
        ready.put(str(error))


@contextlib.contextmanager
def running_server(config: PolicyConfig, checkpoint: Path) -> Iterator[None]:
    """Run a server in a child process for the length of a ``with`` block."""
    ctx = mp.get_context("spawn")  # CUDA does not survive forking
    ready = ctx.Queue()
    process = ctx.Process(target=_server_main, args=(config, checkpoint, ready), daemon=True)
    process.start()
    try:
        error = ready.get(timeout=_START_TIMEOUT)
        if error:
            raise ServerStartError(error)
        yield
    finally:
        process.terminate()
        process.join()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", help="checkpoint path (default: the base model)")
    parser.add_argument("--policy-config", default=DEFAULT_POLICY_CONFIG)
    args = parser.parse_args()
    config = load_policy_config(args.policy_config)
    checkpoint = resolve_checkpoint(args.ckpt, config.base_checkpoint)
    print(f"Serving {checkpoint} on localhost:{config.port}. Ctrl+C to stop.")
    with contextlib.suppress(KeyboardInterrupt):
        serve(config, checkpoint)


if __name__ == "__main__":
    main()
