"""Short, repo-relative paths for log and console output.

Keep this module free of heavy imports.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
_PREFIX = str(REPO_ROOT) + os.sep


def short_path(p: Any) -> str:
    """``p`` relative to the repo root if it lies inside it, else unchanged.

    Paths outside the repo (HF caches, shared datasets) stay absolute.
    """
    s = os.path.normpath(os.fspath(p)) if isinstance(p, (str, os.PathLike)) else str(p)
    if s == str(REPO_ROOT):
        return "."
    return s[len(_PREFIX):] if s.startswith(_PREFIX) else s


def shorten_arg(x: Any) -> Any:
    """``short_path`` for path-like values and absolute repo paths given as strings."""
    if isinstance(x, os.PathLike) or (isinstance(x, str) and x.startswith(_PREFIX)):
        return short_path(x)
    return x


__all__ = ["REPO_ROOT", "short_path", "shorten_arg"]
