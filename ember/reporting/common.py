"""Shared loading for the reporting commands.

Each checkpoint folder holds ``evaluation/evaluation_summary.json``. These
helpers find and read those files and pick rows from them, for both the
current summary format and older ones (string-valued rows, train rows from
all three train CSVs).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Optional, Sequence, Tuple

from ember.display import short_path

ROOT_DIR = Path(__file__).resolve().parents[2]
SUMMARY_GLOB = "**/evaluation/evaluation_summary.json"

TRAIN_EVAL_BY_METHOD = {
    "pisces": "open",
    "crisp": "mc",
    "rmu": "mc",
    "snmf": "mc",
    "ember": "mc",
    "elm": "mc",
    "npo_rt": "mc",
}


def to_float(v: Any, *, bool_as_none: bool = False) -> Optional[float]:
    """Finite float from a number or numeric string, else None."""
    if v is None:
        return None
    if isinstance(v, bool):
        return None if bool_as_none else float(v)
    if isinstance(v, (int, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    s = str(v).strip()
    if not s:
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    return f if math.isfinite(f) else None


def under_root(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def iter_summaries(checkpoints_root: Path, *, warn: bool = True
                   ) -> Iterator[Tuple[Path, Dict[str, Any]]]:
    """``(path, summary)`` for every readable summary under ``checkpoints_root``, sorted."""
    for path in sorted(under_root(checkpoints_root).glob(SUMMARY_GLOB)):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            if warn:
                print(f"[warn] failed to read {short_path(path)}: {exc}")
            continue
        if isinstance(data, dict):
            yield path, data


def base_method(method: str) -> str:
    name = str(method).lower()
    if name.endswith("_ef"):
        return name[:-3]
    return name


def norm_concept(name: str) -> str:
    return " ".join(str(name).replace("_", " ").split()).casefold()


def resolve_train_eval(summary: Dict[str, Any]) -> str:
    train_eval = str(summary.get("train_eval", "")).strip().lower()
    if train_eval in {"mc", "open"}:
        return train_eval
    method = base_method(str(summary.get("method", "")))
    return TRAIN_EVAL_BY_METHOD.get(method, "mc")


def test_row(summary: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """First ``final_test_<mode>`` row of a summary, or {}."""
    rows = (summary.get("test") or {}).get(f"final_test_{mode}") or []
    return rows[0] if rows else {}


def pick_train_row(summary: Dict[str, Any]) -> Dict[str, Any]:
    train = summary.get("train", {}) or {}
    for key in ("top_hps_valid", "top_hps", "hps"):
        rows = train.get(key, []) or []
        if rows:
            return rows[0]
    return {}


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)
