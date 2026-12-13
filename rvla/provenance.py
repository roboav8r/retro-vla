"""Where a dataset or checkpoint came from."""

from __future__ import annotations

import subprocess

from rvla.config import REPO_ROOT


def git_commit() -> str:
    """Current commit, with "-dirty" added if there are uncommitted changes."""
    result = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=12", "--exclude=*"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()
