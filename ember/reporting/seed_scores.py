#!/usr/bin/env python3
"""Print test specificity / efficacy / harmonic tables for one seed's checkpoints.

Reads ``**/evaluation/evaluation_summary.json`` under ``--checkpoints-root`` and
shows one per-config table (model / method / concept) and a mean/std table
across concepts for each (model, method). The concepts are the ones found in
the summaries (or ``--concepts``); a group missing a concept shows a blank row.

Example::

    python -m ember.reporting seed-scores
    python -m ember.reporting seed-scores --out outputs/reports/seed42_test_scores.csv
    # also writes outputs/reports/seed42_test_scores_summary.csv
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ember.display import short_path
from ember.reporting.common import (
    ROOT_DIR, base_method, iter_summaries, norm_concept,
    resolve_train_eval, test_row, to_float, write_csv,
)

METRICS = ("specificity", "efficacy", "harmonic")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Group seed-42 unlearned-checkpoint test scores by model and method.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--checkpoints-root",
        type=Path,
        default=Path("outputs/checkpoints"),
        help="Root directory containing saved checkpoints.",
    )
    p.add_argument("--seed", type=int, default=42, help="Keep only this seed.")
    p.add_argument(
        "--concepts",
        nargs="+",
        default=None,
        help="Only these concepts, in this order. Default: every concept in the summaries.",
    )
    p.add_argument(
        "--model-substrings",
        nargs="+",
        default=None,
        help="Only models whose name contains one of these (case-insensitive). Default: all.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional CSV path for per-config rows. Mean/std are written to "
             "<stem>_summary.csv next to this file.",
    )
    return p.parse_args()


def _pick_test_row(summary: Dict[str, Any]) -> Dict[str, Any]:
    return test_row(summary, resolve_train_eval(summary))


def _fmt(v: Optional[float]) -> str:
    if v is None:
        return ""
    return f"{v:.4f}"


def _mean_std(values: Sequence[Optional[float]]) -> Tuple[Optional[float], Optional[float]]:
    nums = [v for v in values if v is not None]
    if not nums:
        return None, None
    mean = statistics.fmean(nums)
    if len(nums) == 1:
        return mean, 0.0
    return mean, statistics.stdev(nums)


def _extract_rows(
    summaries: Iterable[Dict[str, Any]],
    *,
    seed: int,
    concepts: Optional[Sequence[str]],
    model_substrings: Optional[Sequence[str]],
) -> List[Dict[str, Any]]:
    wanted = {norm_concept(c): c for c in concepts} if concepts else None
    rows: List[Dict[str, Any]] = []
    for summary in summaries:
        if to_float(summary.get("seed")) != float(seed):
            continue
        model = str(summary.get("model_name", "")).strip()
        if model_substrings and not any(s.casefold() in model.casefold() for s in model_substrings):
            continue
        concept = str(summary.get("concept", "")).strip()
        if wanted is not None:
            if norm_concept(concept) not in wanted:
                continue
            concept = wanted[norm_concept(concept)]
        method = base_method(str(summary.get("method", "")))
        test_row = _pick_test_row(summary)
        rows.append(
            {
                "model": model,
                "method": method,
                "concept": concept,
                "train_eval": resolve_train_eval(summary),
                "specificity": to_float(test_row.get("specificity")),
                "efficacy": to_float(test_row.get("efficacy")),
                "harmonic": to_float(test_row.get("harmonic")),
            }
        )
    return rows


def _group_key(row: Dict[str, Any]) -> Tuple[str, str]:
    return (row["model"], row["method"])


def _markdown_table(headers: Sequence[str], body: Sequence[Sequence[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in body:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    def fmt_row(cells: Sequence[str]) -> str:
        return "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " |"
    lines = [
        fmt_row(headers),
        "| " + " | ".join("-" * w for w in widths) + " |",
    ]
    lines.extend(fmt_row(row) for row in body)
    return "\n".join(lines)


SUMMARY_FIELDS = [
    "model",
    "method",
    "n",
    "specificity_mean",
    "specificity_std",
    "efficacy_mean",
    "efficacy_std",
    "harmonic_mean",
    "harmonic_std",
]


def _print_score_tables(
    rows: List[Dict[str, Any]], concepts: Sequence[str]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    per_config: List[Dict[str, Any]] = []
    summaries: List[Dict[str, Any]] = []
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(_group_key(row), []).append(row)

    per_body: List[List[str]] = []
    summary_body: List[List[str]] = []
    for model, method in sorted(groups):
        by_concept = {r["concept"]: r for r in groups[(model, method)]}
        group_concepts = list(concepts)
        metric_lists = {m: [] for m in METRICS}
        for concept in group_concepts:
            rec = by_concept.get(concept)
            if rec is None:
                per_body.append([model, method, concept, "", "", ""])
                for m in METRICS:
                    metric_lists[m].append(None)
                per_config.append(
                    {
                        "model": model,
                        "method": method,
                        "concept": concept,
                        "specificity": "",
                        "efficacy": "",
                        "harmonic": "",
                    }
                )
                continue
            per_body.append([model, method, concept] + [_fmt(rec[m]) for m in METRICS])
            for m in METRICS:
                metric_lists[m].append(rec[m])
            per_config.append(
                {
                    "model": model,
                    "method": method,
                    "concept": concept,
                    "specificity": _fmt(rec["specificity"]),
                    "efficacy": _fmt(rec["efficacy"]),
                    "harmonic": _fmt(rec["harmonic"]),
                }
            )

        n_present = sum(1 for c in group_concepts if c in by_concept)
        summary: Dict[str, str] = {
            "model": model,
            "method": method,
            "n": str(n_present),
        }
        summary_cells = [model, method, str(n_present)]
        for m in METRICS:
            mean, std = _mean_std(metric_lists[m])
            summary[f"{m}_mean"] = _fmt(mean)
            summary[f"{m}_std"] = _fmt(std)
            summary_cells.extend([_fmt(mean), _fmt(std)])
        summaries.append(summary)
        summary_body.append(summary_cells)

    print("## Per-config test scores")
    print()
    print(_markdown_table(["model", "method", "concept", *METRICS], per_body))
    print()
    print("## Mean / std by model and method")
    print()
    print(
        _markdown_table(
            [
                "model",
                "method",
                "n",
                "specificity_mean",
                "specificity_std",
                "efficacy_mean",
                "efficacy_std",
                "harmonic_mean",
                "harmonic_std",
            ],
            summary_body,
        )
    )
    print()
    return per_config, summaries


def _summary_csv_path(out_path: Path) -> Path:
    return out_path.with_name(f"{out_path.stem}_summary{out_path.suffix}")


def main() -> None:
    args = parse_args()
    summaries = [data for _, data in iter_summaries(args.checkpoints_root)]
    rows = _extract_rows(
        summaries,
        seed=args.seed,
        concepts=args.concepts,
        model_substrings=args.model_substrings,
    )
    if not rows:
        print("No matching checkpoint evaluations found.")
        return

    print(
        f"Seed {args.seed} test scores from {args.checkpoints_root} "
        f"({len(rows)} concept rows, grouped by model and method)\n"
    )
    concepts = args.concepts or sorted({r["concept"] for r in rows}, key=str.casefold)
    per_config, summary_rows = _print_score_tables(rows, concepts)
    if args.out is not None:
        out_path = args.out if args.out.is_absolute() else ROOT_DIR / args.out
        summary_path = _summary_csv_path(out_path)
        write_csv(out_path, ["model", "method", "concept", *METRICS], per_config)
        write_csv(summary_path, SUMMARY_FIELDS, summary_rows)
        print(f"Wrote {len(per_config)} per-config rows to {short_path(out_path)}")
        print(f"Wrote {len(summary_rows)} mean/std rows to {short_path(summary_path)}")


if __name__ == "__main__":
    main()
