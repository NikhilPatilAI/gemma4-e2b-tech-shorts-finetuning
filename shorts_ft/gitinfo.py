"""Tie a result to the exact code that produced it."""

import subprocess
from pathlib import Path


class DirtyTreeError(RuntimeError):
    """There are uncommitted changes, so a commit hash would not describe the code that ran."""


def _git(root: str | Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def clean_head_sha(root: str | Path) -> str:
    changes = _git(root, "status", "--porcelain", "--untracked-files=all")
    if changes:
        raise DirtyTreeError(f"commit these first:\n{changes}")
    return _git(root, "rev-parse", "HEAD")
