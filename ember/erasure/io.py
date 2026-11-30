"""Output path pieces and CSV helpers.

Which columns each CSV holds is decided in :mod:`ember.erasure.schema`.

A run's full paths come from :class:`ember.erasure.paths.RunPaths`. Under
``<output_root>/results/<method[_ef]>/<model_safe>/rank<R>/seed<S>/`` it writes::

        train_<mode>/
            best_embed.csv              # best EMBER delta per concept
            <concept_safe>/
                hps.csv                 # one row per HP cell visited
                top_hps.csv             # top-K rows by harmonic
                top_hps_valid.csv       # top-K re-evaluated with full alpaca
        test_<mode>/
            final_test_mc.csv           # rolled-up across concepts
            final_test_open.csv         # rolled-up across concepts
            <concept_safe>/
                relearning.csv          # per-epoch relearning trace
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from ember.erasure import schema, selection
from ember.utils import _safe_model_name
from ember.display import short_path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"


# ========================================================================== #
# Path helpers                                                                #
# ========================================================================== #

def method_dir_name(method: str, embed_step_enabled: bool) -> str:
    """Return the method subdir name.

    When ``embed_step_enabled`` is True and method is not "ember", appends
    ``_ef`` to signal EMBER was used as a pre-step.
    """
    name = method.lower()
    if name == "ember":
        return name
    if not embed_step_enabled:
        return name
    return f"{name}_ef"


def output_base(output_root: str) -> Path:
    """``output_root`` as an absolute path (relative paths are resolved from the repo root)."""
    root = Path(output_root)
    return root if root.is_absolute() else ROOT_DIR / root


def baseline_dir(model_name: str) -> Path:
    return DATA_DIR / "baselines" / _safe_model_name(model_name)


# ========================================================================== #
# CSV I/O                                                                     #
# ========================================================================== #

def read_csv_safe(path: Path) -> pd.DataFrame:
    """Read CSV or return an empty DataFrame. Never raises on missing/corrupt."""
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"[io] WARN: failed to read {short_path(path)}: {type(e).__name__}: {e}")
        return pd.DataFrame()


def _csv_header(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return next(csv.reader(f), [])


def append_csv_row(path: Path, row: Dict[str, Any],
                   columns: Optional[Sequence[str]] = None) -> None:
    """Append one row to ``path``, creating parent dirs + header on first write.

    If ``columns`` is given, the row is re-indexed to that column order; cells
    missing from ``row`` become NaN. Appending to an existing file follows
    that file's header. A file written with more columns (by an older run)
    gets NaN in the extra ones. A row with columns the file lacks is refused,
    so columns never shift.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    if columns is not None:
        df = df.reindex(columns=list(columns))
    if path.exists():
        header = _csv_header(path)
        missing = [c for c in df.columns if c not in header]
        if header and missing:
            raise ValueError(
                f"{path} has no columns {missing}; it was written by a run with "
                "different settings. Use --overwrite or a fresh output_root.")
        if header:
            df = df.reindex(columns=header)
    df.to_csv(path,
              mode="a" if path.exists() else "w",
              header=not path.exists(),
              index=False)


def save_json_atomic(path: Path, obj: Any) -> None:
    """Atomic JSON write via tmp-file + rename. Survives mid-write crashes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ========================================================================== #
# Done-set tracking (resume support)                                          #
# ========================================================================== #

def load_done_set(hp_csv: Path, key_cols: Sequence[str]) -> set:
    """Return the set of HP-tuples already present in ``hp_csv``.

    Used to skip already-evaluated grid cells when resuming a partial run.
    """
    if not hp_csv.exists():
        return set()
    df = read_csv_safe(hp_csv)
    if df.empty:
        return set()
    missing = [c for c in key_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{hp_csv} missing key columns {missing}; has {list(df.columns)}")

    done: set = set()
    for _, r in df.iterrows():
        tpl: List[Any] = []
        valid = True
        for c in key_cols:
            v = r[c]
            if pd.isna(v):
                valid = False
                break
            tpl.append(schema.cast_key_cell(c, v))
        if valid:
            done.add(tuple(tpl))
    return done


# ========================================================================== #
# Selection helpers                                                           #
# ========================================================================== #

# Ranking and tie-break rules live in ember.erasure.selection (torch-free).

def write_topk(hp_csv: Path, out_path: Path, concept: str, *, k: int,
               max_invalid_rate: float) -> Optional["selection.Selection"]:
    """Write ``concept``'s top-K grid rows (by ``harmonic``) to ``out_path``.

    Cells above ``max_invalid_rate`` unparseable answers are not eligible
    (unless none passes; see :func:`selection.select`).
    """
    df = read_csv_safe(hp_csv)
    if df.empty:
        return None
    if "concept" in df.columns:
        df = df[df["concept"].astype(str) == str(concept)].copy()
    sel = selection.select(df, primary=selection.HARMONIC,
                           max_invalid_rate=max_invalid_rate, k=k)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sel.rows.to_csv(out_path, index=False)
    return sel


def load_best_embed_map(best_embed_csv: Path) -> Dict[str, float]:
    """Return ``{concept: best_delta_embed}`` from a saved best-embed CSV."""
    df = read_csv_safe(best_embed_csv)
    if df.empty or "concept" not in df.columns or "delta_embed" not in df.columns:
        return {}
    return {str(r["concept"]): float(r["delta_embed"]) for _, r in df.iterrows()}


__all__ = [
    "ROOT_DIR",
    "DATA_DIR",
    "method_dir_name",
    "output_base",
    "baseline_dir",
    "read_csv_safe",
    "append_csv_row",
    "save_json_atomic",
    "load_done_set",
    "write_topk",
    "load_best_embed_map",
]
