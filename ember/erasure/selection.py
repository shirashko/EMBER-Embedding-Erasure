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

Ranking follows the original code: by the ranking column (descending), then by
:data:`TIEBREAK_COLS` (ascending; for the EMBER best-delta pick, the smaller
``delta_embed``). One addition: candidates that tie exactly on the ranking score
are ordered by their invalid rate first, max(``qa_invalid``, ``mmlu_invalid``) with a
missing value counted as 0, so of two equally scored cells the one with fewer
unparseable answers wins. No candidate is excluded for its invalid rate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def invalid_rate(df: pd.DataFrame) -> pd.Series:
    """Per row: max(qa_invalid, mmlu_invalid); a missing value or column counts as 0."""
    cols = [c for c in INVALID_RATE_COLS if c in df.columns]
    if not cols:
        return pd.Series(0.0, index=df.index)
    return df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).max(axis=1)


_INVALID_KEY = "__invalid_rate"
TIE_BREAK = "max(qa_invalid, mmlu_invalid), then smaller parameters"


# A method-specific tie-break: ``[(column, ascending), ...]`` applied after the
# invalid rate. ``None`` means :data:`TIEBREAK_COLS`, all ascending (every method
# except NPO+RT; see :attr:`ember.erasure.methods.base.Method.tiebreak`).
TieBreak = Optional[Sequence[Tuple[str, bool]]]


def topk(df: pd.DataFrame, k: int, primary: str, tiebreak: TieBreak = None) -> pd.DataFrame:
    """Top-``k`` rows by ``primary`` (descending) with deterministic tie-breaks.

    Exact ties on ``primary`` go to the lower invalid rate, then to ``tiebreak``
    (default: :data:`TIEBREAK_COLS`, ascending).
    """
    if df.empty:
        return df
    require_filled(df, primary)
    work = df.copy()
    work[primary] = pd.to_numeric(work[primary], errors="coerce")
    work[_INVALID_KEY] = invalid_rate(work)
    order = [(c, True) for c in TIEBREAK_COLS] if tiebreak is None else list(tiebreak)
    order = [(c, asc) for c, asc in order if c in work.columns and c != primary]
    ranked = work.sort_values(by=[primary, _INVALID_KEY] + [c for c, _ in order],
                              ascending=[False, True] + [asc for _, asc in order],
                              kind="mergesort").head(k)
    return ranked.drop(columns=[_INVALID_KEY])


def describe_tiebreak(tiebreak: TieBreak) -> str:
    """Human-readable tie-break rule, stored in ``evaluation_summary.json``."""
    if tiebreak is None:
        return TIE_BREAK
    parts = [f"{'smaller' if asc else 'larger'} {c}" for c, asc in tiebreak]
    return "max(qa_invalid, mmlu_invalid), then " + ", then ".join(parts)


@dataclass
class Selection:
    """Result of :func:`select`: the chosen rows and how they were chosen."""
    rows: pd.DataFrame
    rank_column: str
    n_candidates: int
    tie_break: str = TIE_BREAK

    @property
    def best(self) -> Optional[pd.Series]:
        return None if self.rows.empty else self.rows.iloc[0]

    def describe(self, source: Optional[str] = None) -> Dict[str, Any]:
        """How the rows were chosen; stored as ``selection`` in
        ``evaluation_summary.json`` so results selected under different rules
        can be told apart."""
        out = {"source": source} if source is not None else {}
        return {**out, "rank_column": self.rank_column, "tie_break": self.tie_break,
                "n_candidates": self.n_candidates}


def select(df: pd.DataFrame, *, primary: str, k: int = 1,
           tiebreak: TieBreak = None) -> Selection:
    """The top ``k`` rows by ``primary`` (see :func:`topk` for ties)."""
    if df.empty:
        return Selection(df, primary, 0, describe_tiebreak(tiebreak))
    return Selection(rows=topk(df, k=k, primary=primary, tiebreak=tiebreak),
                     rank_column=primary, n_candidates=len(df),
                     tie_break=describe_tiebreak(tiebreak))


def select_embed_delta(df: pd.DataFrame, *, primary: str) -> Selection:
    """Best EMBER-grid row (one ``delta_embed``) for one concept.

    Ranked by ``primary``; exact ties go to the lower invalid rate, then to the
    smaller ``delta_embed``. If every row scores exactly 0, the smallest-delta row
    is returned with ``delta_embed`` forced to 0.0: no delta helped, so the
    embedding step is skipped.

    ``primary`` must be fully filled. (The original code read a missing
    ``harmonic_alpaca`` as 0, so skipping the LLM judge silently forced delta to 0.)
    """
    work = df.copy()
    work["delta_embed"] = pd.to_numeric(work["delta_embed"], errors="coerce")
    work = work.dropna(subset=["delta_embed"])
    if work.empty:
        raise SelectionError("select_embed_delta: no rows with a valid delta_embed")
    require_filled(work, primary, "EMBER-grid rows")
    work[primary] = pd.to_numeric(work[primary], errors="coerce")
    if (work[primary] == 0.0).all():
        rows = work.sort_values(by="delta_embed", kind="mergesort").iloc[[0]].copy()
        rows["delta_embed"] = 0.0
    else:
        work[_INVALID_KEY] = invalid_rate(work)
        rows = work.sort_values(by=[primary, _INVALID_KEY, "delta_embed"],
                                ascending=[False, True, True],
                                kind="mergesort").iloc[[0]].drop(columns=[_INVALID_KEY])
    return Selection(rows=rows, rank_column=primary, n_candidates=len(work))


__all__ = [
    "HARMONIC", "HARMONIC_ALPACA", "TIEBREAK_COLS", "INVALID_RATE_COLS", "TIE_BREAK",
    "SelectionError", "Selection",
    "TieBreak", "describe_tiebreak",
    "rank_column", "require_filled", "invalid_rate", "topk", "select", "select_embed_delta",
]
