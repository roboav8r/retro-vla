"""Import your own ROM into stable-retro after checking its SHA-1."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

from rvla.config import DEFAULT_CONFIG, load_config

COPIER_HEADER = 512  # bytes some SNES dumpers prepend


def normalized_rom(data: bytes, expected_sha1: str) -> bytes | None:
    """Return ROM bytes matching the hash, dropping a copier header if present."""
    for candidate in (data, data[COPIER_HEADER:]):
        if hashlib.sha1(candidate).hexdigest() == expected_sha1:
            return candidate
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rom", type=Path, help="path to your unzipped ROM (.sfc or .smc)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    game = load_config(args.config).game

    if not args.rom.is_file():
        print(f"error: no such file: {args.rom}", file=sys.stderr)
        return 1
    data = args.rom.read_bytes()
    rom = normalized_rom(data, game.rom_sha1)
    if rom is None:
        print(
            f"error: this ROM does not match {game.title}.\n"
            f"  expected SHA-1 {game.rom_sha1}\n"
            f"  got            {hashlib.sha1(data).hexdigest()}\n"
            "It may be another region or revision, a patched copy, or still zipped.",
            file=sys.stderr,
        )
        return 1

    # The importer scans a directory, so give it one holding only this file.
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "rom.sfc").write_bytes(rom)
        subprocess.run([sys.executable, "-m", "stable_retro.import", tmp], check=True)

    import stable_retro as retro

    errors = retro.data.verify_hash(game.id)
    if errors:
        print(f"error: import failed verification: {errors}", file=sys.stderr)
        return 1
    print(f"OK: {game.title} imported and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
