"""Load the repository's ``.env`` file into the process environment.

Entry points must call :func:`load_env` before importing torch, transformers,
huggingface_hub or any ``ember`` module that pulls them in. Those libraries read
``HF_HOME`` / ``HUGGINGFACE_HUB_CACHE`` once, at import time, so cache paths set
in ``.env`` after that point are silently ignored.

Entry points also call :func:`check_package_location` at startup. ``ember`` is
usually an editable install that points at one checkout, so a run launched
from another clone or worktree can import the wrong checkout's code without
any error.

Keep this module free of heavy imports.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PACKAGE_ROOT / ".env"


def cache_dir() -> Path:
    """Where computed data caches live: ``$EMBER_CACHE_DIR`` if set, else ``<repo>/data``.

    Baselines (``baselines/``, ``baseline_samples/``), the MMLU question cache
    (``mmlu_cache.json``) and ELM's fluency data (``elm_consistency/``) go here, so
    several checkouts (e.g. fixed run clones) can share one cache.
    """
    value = os.environ.get("EMBER_CACHE_DIR", "").strip()
    return Path(value).expanduser() if value else PACKAGE_ROOT / "data"


def load_env() -> bool:
    """Load ``<repo>/.env``; variables already set in the environment win.

    Returns True if the file existed and was loaded.
    """
    return load_dotenv(ENV_PATH, override=False)


def launch_repo(cwd: Optional[Path] = None) -> Optional[Path]:
    """The checkout a run was launched from, or None if there isn't one.

    ``$REPO_ROOT`` (set by the shell runners) wins. Otherwise this is the
    nearest ancestor of ``cwd`` that contains ``ember/__init__.py``.
    """
    env_root = os.environ.get("REPO_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    here = (cwd or Path.cwd()).resolve()
    for d in (here, *here.parents):
        if (d / "ember" / "__init__.py").is_file():
            return d
    return None


def check_package_location(cwd: Optional[Path] = None) -> bool:
    """Print which ``ember`` package is imported, and warn if it is from another checkout.

    Returns False when the run was launched from a checkout other than the
    one ``ember`` is imported from.
    """
    package = PACKAGE_ROOT / "ember"
    print(f"[ember] package: {package}", flush=True)
    repo = launch_repo(cwd)
    if repo is None or repo == PACKAGE_ROOT:
        return True
    print(
        f"[ember] WARNING: ember is imported from {package}, but this run was "
        f"launched from {repo}. The code (and .env) of the other checkout is "
        f"used. Run with PYTHONPATH={repo} or from that checkout.",
        file=sys.stderr, flush=True,
    )
    return False


__all__ = ["ENV_PATH", "PACKAGE_ROOT", "cache_dir", "check_package_location", "launch_repo",
           "load_env"]
