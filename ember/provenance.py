"""Which code a run used: the git commit of the checkout and whether it had uncommitted changes.

:func:`code_version` is read once per process (at pipeline start) and cached, so a
long run records the tree as it was when it started, even if files change later.
The result goes into ``timing.json`` and each checkpoint's ``evaluation_summary.json``.
"""
from __future__ import annotations

import functools
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from ember.env import PACKAGE_ROOT

MAX_LISTED = 20


def _git(repo: Path, *args: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                             text=True, timeout=60, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout


def read_code_version(repo: Path = PACKAGE_ROOT) -> Dict[str, Any]:
    """``{"commit", "dirty", "changed_files"}`` for ``repo``; commit and dirty are None
    when it is not a git checkout (or git is missing).

    ``dirty`` counts modified, staged and untracked (non-ignored) files, including
    modified submodules; ``changed_files`` lists up to MAX_LISTED of them.
    """
    head = _git(repo, "rev-parse", "HEAD")
    status = _git(repo, "status", "--porcelain")
    if head is None or status is None:
        return {"commit": None, "dirty": None, "changed_files": []}
    changed: List[str] = [line[3:] for line in status.splitlines() if line.strip()]
    return {"commit": head.strip(), "dirty": bool(changed), "changed_files": changed[:MAX_LISTED]}


@functools.lru_cache(maxsize=None)
def code_version() -> Dict[str, Any]:
    """This process's checkout, read on first call and then cached."""
    return read_code_version(PACKAGE_ROOT)
