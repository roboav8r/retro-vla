import hashlib
import runpy

from rvla.config import REPO_ROOT

normalized_rom = runpy.run_path(str(REPO_ROOT / "scripts" / "import_rom.py"))["normalized_rom"]


def test_plain_headered_and_wrong_roms():
    rom = bytes(range(256)) * 8
    sha = hashlib.sha1(rom).hexdigest()
    assert normalized_rom(rom, sha) == rom
    assert normalized_rom(b"\0" * 512 + rom, sha) == rom
    assert normalized_rom(rom + b"x", sha) is None
