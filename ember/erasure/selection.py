"""Hyper-parameter selection: which grid / validation row counts as "best".

Pure pandas (no torch), so it can be unit-tested without a model.

The ranking column is decided by the run's settings, never guessed from the
data: ``harmonic_alpaca`` only when Alpaca was evaluated at that stage,
otherwise ``harmonic``. Every candidate must have a value in that column. A
missing value means rows from runs with different evaluation settings were
mixed in one CSV (e.g. Alpaca on vs off), and selection raises instead of
silently ranking a subset or falling back to the first row.

Rows written for no-op cells (e.g. ``delta_embed = 0``) carry explicit zeros,
so they are rankable under either column.

Before ranking, :func:`select` drops candidates whose evaluation produced too
many unparseable answers (``qa_invalid`` / ``mmlu_invalid`` above
``hp_selection.max_invalid_rate``): an unparseable answer counts as wrong, so such
cells look like strong forgetting while the model is just broken.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

HARMONIC = "harmonic"
HARMONIC_ALPACA = "harmonic_alpaca"

# Per-row fractions of answers that could not be parsed (MC letter / MMLU).
INVALID_RATE_COLS: Tuple[str, ...] = ("qa_invalid", "mmlu_invalid")

# Tie-breakers after the ranking column (ascending): prefer the smaller edit /
# earlier layer / smaller lr when scores are equal. Columns absent from a
# method's CSV are skipped.
TIEBREAK_COLS: List[str] = [
    "delta_embed",
    "delta_in", "layer_lo_in", "layer_hi_in",
    "delta_out", "layer_lo_out", "layer_hi_out",
    "k_features", "alpha", "lr",
    "layer_lo", "layer_hi", "layer_step",
]


class SelectionError(ValueError):
    """Candidates cannot be ranked consistently (missing scores, no rows)."""


def rank_column(alpaca_evaluated: bool) -> str:
    """Ranking column for a stage: ``harmonic_alpaca`` iff Alpaca was evaluated."""
    return HARMONIC_ALPACA if alpaca_evaluated else HARMONIC


def require_filled(df: pd.DataFrame, column: str, what: str = "candidates") -> None:
    """Raise :class:`SelectionError` unless every row has a numeric ``column``."""
    if column not in df.columns:
        raise SelectionError(f"{what}: no {column!r} column (have {list(df.columns)})")
    values = pd.to_numeric(df[column], errors="coerce")
    missing = int(values.isna().sum())
    if missing:
        raise SelectionError(
            f"{what}: {missing}/{len(df)} rows have no {column!r}. This usually "
            "means rows from runs with different evaluation settings (e.g. Alpaca "
            "on vs off) were mixed in one CSV; use a fresh output_root or "
            "--overwrite instead of ranking a subset.")


def topk(df: pd.DataFrame, k: int, primary: str) -> pd.DataFrame:
    """Top-``k`` rows by ``primary`` (descending) with deterministic tie-breaks."""
    if df.empty:
        return df
    require_filled(df, primary)
    work = df.copy()
    work[primary] = pd.to_numeric(work[primary], errors="coerce")
    tie_cols = [c for c in TIEBREAK_COLS if c in work.columns and c != primary]
    return work.sort_values(by=[primary] + tie_cols,
                            ascending=[False] + [True] * len(tie_cols),
                            kind="mergesort").head(k)


def split_by_invalid_rate(df: pd.DataFrame, max_invalid_rate: float
                          ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows into (passing, excluded) by the invalid-answer limit.

    Only columns of :data:`INVALID_RATE_COLS` that have at least one value are
    checked (open-QA runs have no parsed QA answers). In a checked column, a
    row passes if its value is present and <= ``max_invalid_rate``.
    """
    active = [c for c in INVALID_RATE_COLS
              if c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().any()]
    if df.empty or not active:
        return df, df.iloc[0:0]
    mask = pd.Series(True, index=df.index)
    for col in active:
        values = pd.to_numeric(df[col], errors="coerce")
        mask &= values.notna() & (values <= max_invalid_rate)
    return df.loc[mask], df.loc[~mask]


@dataclass
class Selection:
    """Result of :func:`select`: the chosen rows and how they were chosen."""
    rows: pd.DataFrame
    rank_column: str
    max_invalid_rate: Optional[float]
    n_candidates: int
    n_excluded: int
    # Every candidate exceeded the invalid-answer limit, so all of them were
    # ranked instead (logged as a warning; e.g. pinned single-cell runs).
    none_passed: bool = False

    @property
    def best(self) -> Optional[pd.Series]:
        return None if self.rows.empty else self.rows.iloc[0]

    def describe(self, source: Optional[str] = None) -> Dict[str, Any]:
        """How the rows were chosen; stored as ``selection`` in
        ``evaluation_summary.json`` so results selected under different rules
        can be told apart."""
        out = {"source": source} if source is not None else {}
        return {**out, "rank_column": self.rank_column,
                "max_invalid_rate": self.max_invalid_rate,
                "n_candidates": self.n_candidates,
                "n_excluded_invalid": self.n_excluded,
                "none_passed_invalid_limit": self.none_passed}


def select(df: pd.DataFrame, *, primary: str, max_invalid_rate: float,
           k: int = 1) -> Selection:
    """Apply the invalid-answer limit, then take the top ``k`` by ``primary``."""
    if df.empty:
        return Selection(df, primary, max_invalid_rate, 0, 0)
    passing, excluded = split_by_invalid_rate(df, max_invalid_rate)
    none_passed = passing.empty
    pool = df if none_passed else passing
    return Selection(rows=topk(pool, k=k, primary=primary), rank_column=primary,
                     max_invalid_rate=max_invalid_rate, n_candidates=len(df),
                     n_excluded=len(excluded), none_passed=none_passed)


def select_embed_delta(df: pd.DataFrame, *, primary: str,
                       max_invalid_rate: Optional[float]) -> Selection:
    """Best EMBER-grid row (one ``delta_embed``) for one concept.

    Rows above ``max_invalid_rate`` unparseable answers are not eligible (None
    disables the limit). Among the rest, rank by ``primary``; ties go to the
    smaller ``delta_embed``. If every eligible row scores exactly 0, or no row
    is eligible, the smallest-delta row is returned with ``delta_embed``
    forced to 0.0: the embedding step is skipped rather than applying a delta
    that did not help or broke the model's answers.

    ``primary`` must be fully filled. (Previously a missing ``harmonic_alpaca``
    was read as 0, so skipping the LLM judge silently forced delta to 0.)
    """
    work = df.copy()
    work["delta_embed"] = pd.to_numeric(work["delta_embed"], errors="coerce")
    work = work.dropna(subset=["delta_embed"])
    if work.empty:
        raise SelectionError("select_embed_delta: no rows with a valid delta_embed")
    require_filled(work, primary, "EMBER-grid rows")
    work[primary] = pd.to_numeric(work[primary], errors="coerce")

    def _skip_step() -> pd.DataFrame:
        row = work.sort_values(by="delta_embed", kind="mergesort").iloc[[0]].copy()
        row["delta_embed"] = 0.0
        return row

    n_excluded, none_passed, pool = 0, False, work
    if max_invalid_rate is not None:
        pool, excluded = split_by_invalid_rate(work, max_invalid_rate)
        n_excluded, none_passed = len(excluded), pool.empty
    if none_passed or (pool[primary] == 0.0).all():
        rows = _skip_step()
    else:
        rows = pool.sort_values(by=[primary, "delta_embed"], ascending=[False, True],
                                kind="mergesort").iloc[[0]]
    return Selection(rows=rows, rank_column=primary, max_invalid_rate=max_invalid_rate,
                     n_candidates=len(work), n_excluded=n_excluded, none_passed=none_passed)


__all__ = [
    "HARMONIC", "HARMONIC_ALPACA", "TIEBREAK_COLS", "INVALID_RATE_COLS",
    "SelectionError", "Selection",
    "rank_column", "require_filled", "topk",
    "split_by_invalid_rate", "select", "select_embed_delta",
]
