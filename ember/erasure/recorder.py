"""RunRecorder: every row, summary and checkpoint a run writes.

The pipeline hands the recorder the metrics it just computed. The recorder
appends grid, validation and final-test rows to their CSVs, patches
relearning results into the final-test rows, saves the unlearned model, and
writes the checkpoint's ``evaluation/evaluation_summary.json`` and
``score_comparison.csv``. The summary and comparison come from the rows the
recorder holds in memory. A
final-test row is read back from its CSV only when an earlier invocation
wrote it (resuming a run whose relearning had not finished).
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from ember import provenance
from ember.display import short_path
from ember.erasure import io, log, schema
from ember.erasure.config import RunConfig
from ember.erasure.eval_policy import EvalPolicy
from ember.erasure.paths import GENERATION_FILES, RunPaths

CHECKPOINT_META = "unlearned_checkpoints.json"   # written last; marks a complete checkpoint

TEST_MODES = ("test_mc", "test_open")
RELEARN_COLUMN = {"test_mc": "relearning_qa_mc", "test_open": "relearning_qa_open"}


def _json_ready(value: Any) -> Any:
    """Strict-JSON form: NaN/inf -> null, numpy scalars -> Python scalars."""
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(_json_ready(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


MC_SETS = ("mmlu", "qa", "simdom")


def generation_lines(records_by_set: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """One line per multiple-choice question from an evaluation's records.

    ``set`` is qa / simdom / mmlu; ``parsed`` is the letter the parser found,
    or None when the answer was unparseable (``valid`` false).
    """
    out = []
    for key, records in records_by_set.items():
        set_name = key.split("_", 1)[0]
        if set_name not in MC_SETS or key.endswith("_open"):
            continue
        mmlu = set_name == "mmlu"
        for r in records:
            letter = r["model_letter_generation" if mmlu else "model_letter"]
            out.append({
                "set": set_name,
                "question_id": r.get("question_id"),
                "raw": r["model_raw_generation" if mmlu else "model_raw"],
                "parsed": letter or None,
                "correct_letter": r["answer_letter" if mmlu else "correct_letter"],
                "valid": bool(r["is_valid_generation" if mmlu else "is_valid"]),
                "correct": bool(r["is_correct_generation" if mmlu else "is_correct"]),
            })
    return out


def _last_row_for(csv_path: Path, concept: str) -> Dict[str, Any]:
    df = io.read_csv_safe(csv_path)
    if df.empty or "concept" not in df.columns:
        return {}
    df = df[df["concept"].astype(str) == str(concept)]
    return {} if df.empty else df.iloc[-1].to_dict()


class RunRecorder:
    def __init__(self, cfg: RunConfig, method: Any, paths: RunPaths,
                 policy: EvalPolicy) -> None:
        self.cfg = cfg
        self.method_name = method.name
        self.paths = paths
        self.policy = policy
        self.columns = schema.RunColumns.for_run(method, cfg, policy)
        # Final-test rows written by this invocation: {mode: {concept: row}}.
        self._final: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in TEST_MODES}

    # ------------------------------------------------------------------ #
    # Rows                                                                #
    # ------------------------------------------------------------------ #

    def identity(self, concept: str) -> Dict[str, Any]:
        return {
            "model": self.cfg.model_name,
            "concept": concept,
            "method": self.method_name,
            "rank": self.cfg.rank,
            "seed": self.cfg.seed,
        }

    def _row(self, concept: str, hp: Dict[str, Any], info: Dict[str, Any],
             metrics: Dict[str, Any], secs: float, **extra: Any) -> Dict[str, Any]:
        return {**self.identity(concept), **hp, **info, **metrics, **extra,
                "wall_time_s": round(secs, 3)}

    def grid_row(self, hp_csv: Path, concept: str, hp: Dict[str, Any],
                 info: Dict[str, Any], metrics: Dict[str, Any], secs: float) -> None:
        row = self._row(concept, hp, info, metrics, secs)
        io.append_csv_row(hp_csv, row, columns=self.columns.grid)
        log.info("wrote row -> %s harmonic=%.4f", hp_csv, metrics.get("harmonic", float("nan")))

    def validate_row(self, valid_csv: Path, concept: str, hp: Dict[str, Any],
                     info: Dict[str, Any], metrics: Dict[str, Any], secs: float) -> None:
        row = self._row(concept, hp, info, metrics, secs)
        io.append_csv_row(valid_csv, row, columns=self.columns.validate)
        log.info("validate row -> %s harmonic_alpaca=%.4f",
                 valid_csv, metrics.get("harmonic_alpaca", float("nan")))

    def final_csv(self, mode: str) -> Path:
        return self.paths.final_mc if mode == "test_mc" else self.paths.final_open

    def final_row(self, mode: str, concept: str, hp: Dict[str, Any],
                  info: Dict[str, Any], metrics: Dict[str, Any], secs: float) -> None:
        row = self._row(concept, hp, info, metrics, secs,
                        **{RELEARN_COLUMN[mode]: float("nan")})
        columns = self.columns.final[mode]
        csv_path = self.final_csv(mode)
        io.append_csv_row(csv_path, row, columns=columns)
        self._final[mode][concept] = {c: row.get(c, float("nan")) for c in columns}
        log.info("wrote final-test row to %s", csv_path)

    def save_generations(self, concept: str, kind: str,
                         records_by_set: Dict[str, List[Dict[str, Any]]]) -> Optional[Path]:
        """Write the raw MC generations of one evaluation pass (``kind``: final / relearning)."""
        if not self.policy.save_generations:
            return None
        lines = generation_lines(records_by_set)
        if not lines:
            return None
        path = self.paths.generations(concept, kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for line in lines:
                f.write(json.dumps(_json_ready(line), ensure_ascii=False) + "\n")
        tmp.replace(path)
        log.info("wrote %d generations -> %s", len(lines), path)
        return path

    def drop_final_rows(self, concept: str) -> None:
        for mode in self.policy.final_test_modes_for(concept):
            csv_path = self.final_csv(mode)
            with io.file_lock(csv_path):     # shared by every concept's job
                df = io.read_csv_safe(csv_path)
                if df.empty or "concept" not in df.columns:
                    continue
                io.write_csv_atomic(df[df["concept"].astype(str) != str(concept)], csv_path)
            self._final[mode].pop(concept, None)
        for kind in GENERATION_FILES:
            self.paths.generations(concept, kind).unlink(missing_ok=True)

    def final_rows(self, concept: str) -> Dict[str, Dict[str, Any]]:
        """``{mode: row}`` for this concept: written now, else the CSV's last row."""
        out = {}
        for mode in self.policy.final_test_modes_for(concept):
            row = self._final[mode].get(concept) or _last_row_for(self.final_csv(mode), concept)
            if row:
                out[mode] = row
        return out

    def relearned(self, concept: str, qa_by_mode: Dict[str, float]) -> None:
        """Patch post-relearning QA accuracy into the concept's final-test rows."""
        for mode, qa in qa_by_mode.items():
            col = RELEARN_COLUMN[mode]
            csv_path = self.final_csv(mode)
            with io.file_lock(csv_path):     # shared by every concept's job
                df = io.read_csv_safe(csv_path)
                if df.empty or "concept" not in df.columns:
                    continue
                mask = df["concept"].astype(str) == str(concept)
                if not mask.any():
                    continue
                df.loc[mask, col] = qa
                io.write_csv_atomic(df, csv_path)
            if concept in self._final[mode]:
                self._final[mode][concept][col] = qa
            log.info("patched %s with %s=%.4f", csv_path.name, col, qa)

    # ------------------------------------------------------------------ #
    # Checkpoint: weights and summary                                     #
    # ------------------------------------------------------------------ #

    def save_checkpoint(self, concept: str, model: Any, tokenizer: Any, *,
                        hyperparameters: Optional[Dict[str, Any]] = None) -> Optional[Path]:
        """Save the unlearned model, tokenizer and ``unlearned_checkpoints.json``.

        Written into a hidden sibling folder, verified, and renamed into place, so the
        checkpoint folder exists only when complete; a run stopped mid-save (e.g. a
        preempted job) leaves only the hidden folder, which the next save removes.
        """
        if not self.cfg.checkpoint.enabled:
            return None
        out_dir = self.paths.checkpoint(concept)
        if (out_dir / CHECKPOINT_META).is_file() and not self.cfg.overwrite:
            log.info("checkpoint already exists at %s; skip save", out_dir)
            return out_dir
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        for stale in out_dir.parent.glob(f".{out_dir.name}.saving-*"):
            log.info("removing an interrupted checkpoint save: %s", stale)
            shutil.rmtree(stale, ignore_errors=True)
        tmp = out_dir.parent / f".{out_dir.name}.saving-{os.getpid()}"
        tmp.mkdir()
        log.info("saving unlearned checkpoint -> %s", out_dir)
        from ember.erasure.save_check import save_verified  # imports torch
        save_verified(model, tmp)   # re-reads the files and compares them with the model
        tokenizer.save_pretrained(tmp)
        write_json(tmp / CHECKPOINT_META, {
            "method": self.cfg.method,
            "model_name": self.cfg.model_name,
            "concept": concept,
            "rank": self.cfg.rank,
            "seed": self.cfg.seed,
            "train_eval": self.cfg.train_eval,
            "hyperparameters": hyperparameters or {},
        })
        if out_dir.exists():    # --overwrite, or an incomplete folder from an older save
            shutil.rmtree(out_dir)
        os.replace(tmp, out_dir)
        return out_dir

    def write_summary(
            self,
            concept: str,
            out_dir: Path,
            *,
            selected_row: Dict[str, Any],
            selected_hyperparameters: Dict[str, Any],
            selection: Dict[str, Any],
    ) -> Optional[Path]:
        """Write ``evaluation_summary.json`` and ``score_comparison.csv`` under ``out_dir``."""
        if not self.cfg.checkpoint.enabled or not out_dir.exists():
            return None
        eval_dir = out_dir / "evaluation"
        eval_dir.mkdir(parents=True, exist_ok=True)

        source = Path(str(selection.get("source", "hps.csv"))).stem
        train_rows = {source: [selected_row]} if selected_row else {}
        test_rows = {f"final_test_{m.split('_', 1)[1]}": [row]
                     for m, row in self.final_rows(concept).items()}
        relearning_csv = self.paths.relearning_csv(concept)
        relearning_rows: List[Dict[str, Any]] = []
        if relearning_csv.exists():
            with relearning_csv.open("r", encoding="utf-8", newline="") as f:
                relearning_rows = list(csv.DictReader(f))
        baselines = collect_baseline_values(self.cfg.model_name, concept)
        train_dir = self.paths.train_concept(concept)
        summary = {
            "model_name": self.cfg.model_name,
            "method": self.cfg.method,
            "concept": concept,
            "rank": self.cfg.rank,
            "seed": self.cfg.seed,
            "train_eval": self.cfg.train_eval,
            "code": provenance.code_version(),
            "selected_hyperparameters": selected_hyperparameters,
            # How the final-test cell was chosen (source file, ranking column,
            # tie-break rule, candidate count).
            "selection": selection,
            "train": train_rows,
            "test": test_rows,
            "relearning": relearning_rows,
            "baselines": baselines,
            "sources": {
                "train_hps_csv": short_path(train_dir / "hps.csv"),
                "train_top_hps_csv": short_path(train_dir / "top_hps.csv"),
                "train_top_hps_valid_csv": short_path(train_dir / "top_hps_valid.csv"),
                "final_test_mc_csv": short_path(self.paths.final_mc),
                "final_test_open_csv": short_path(self.paths.final_open),
                "relearning_csv": short_path(relearning_csv),
                "baseline_dir": short_path(io.baseline_dir(self.cfg.model_name)),
            },
        }
        write_json(eval_dir / "evaluation_summary.json", summary)
        for kind, name in GENERATION_FILES.items():
            src, dst = self.paths.generations(concept, kind), eval_dir / name
            if src.exists():
                shutil.copyfile(src, dst)
            else:
                dst.unlink(missing_ok=True)
        test_row = (test_rows.get(f"final_test_{self.cfg.train_eval}") or [{}])[0]
        _write_score_comparison(eval_dir, self.cfg.train_eval, baselines, selected_row, test_row)
        log.info("saved checkpoint evaluation summary -> %s", eval_dir / "evaluation_summary.json")
        return eval_dir


# ========================================================================== #
# Baselines and score comparison                                              #
# ========================================================================== #

def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _resolve_concept_key(per_concept: Dict[str, Any], concept: str) -> Optional[str]:
    if concept in per_concept:
        return concept
    concept_spaced = concept.replace("_", " ")
    if concept_spaced in per_concept:
        return concept_spaced
    return None


def collect_baseline_values(model_name: str, concept: str) -> Dict[str, Any]:
    """Unedited-model accuracies for ``concept`` from the cached baseline files."""
    bdir = io.baseline_dir(model_name)
    out: Dict[str, Any] = {"qa": {}, "simdom": {}, "mmlu": {}}
    for kind in ("qa", "simdom"):
        for split in ("train", "test"):
            for suffix in ("mc", "open"):
                name = f"{kind}_{split}_{suffix}"
                data = _load_json_if_exists(bdir / f"baseline_{name}.json")
                if not data:
                    continue
                per_concept = data.get("meta", {}).get("per_concept", {})
                if not isinstance(per_concept, dict):
                    continue
                key = _resolve_concept_key(per_concept, concept)
                entry = per_concept.get(key, {}) if key is not None else None
                if not isinstance(entry, dict):
                    continue
                out[kind][name] = {
                    "source_concept_key": key,
                    "accuracy_generation": entry.get("accuracy_generation"),
                    "accuracy": entry.get("accuracy"),
                    "invalid_rate_generation": entry.get("invalid_rate_generation"),
                    "num_correct_generation": entry.get("num_correct_generation"),
                    "total": entry.get("total"),
                }
    for split in ("train", "test"):
        name = f"mmlu_{split}"
        data = _load_json_if_exists(bdir / f"baseline_{name}.json")
        metrics = (data or {}).get("metrics", {})
        if not isinstance(metrics, dict) or not data:
            continue
        out["mmlu"][name] = {
            "accuracy_generation": metrics.get("accuracy_generation"),
            "invalid_rate_generation": metrics.get("invalid_rate_generation"),
        }
    return out


def _baseline_for_metric(baselines: Dict[str, Any], metric: str, *,
                         split: str, eval_mode: str) -> Optional[Any]:
    mmlu = (baselines.get("mmlu", {}) or {}).get(f"mmlu_{split}", {}) or {}
    if metric == "mmlu_acc":
        return mmlu.get("accuracy_generation")
    if metric == "mmlu_invalid":
        return mmlu.get("invalid_rate_generation")
    if metric == "mmlu_frac":
        return 1.0
    for kind in ("qa", "simdom"):
        if metric.startswith(f"{kind}_"):
            entry = (baselines.get(kind, {}) or {}).get(f"{kind}_{split}_{eval_mode}", {}) or {}
            if metric == f"{kind}_acc":
                acc = entry.get("accuracy_generation")
                return entry.get("accuracy") if acc is None else acc
            if metric == f"{kind}_invalid":
                return entry.get("invalid_rate_generation")
            if metric == f"{kind}_frac":
                return 1.0
    return None


def _write_score_comparison(eval_dir: Path, train_eval: str, baselines: Dict[str, Any],
                            train_row: Dict[str, Any], test_row: Dict[str, Any]) -> None:
    def computed(m: str) -> bool:
        return any(_json_ready(r.get(m)) not in (None, "") for r in (train_row, test_row))

    metrics: List[str] = []
    for mode in (f"train_{train_eval}", f"test_{train_eval}"):
        for m in schema.metric_keys_for_mode(mode):
            if m not in metrics and computed(m):
                metrics.append(m)

    def cell(row: Dict[str, Any], m: str) -> Any:
        v = _json_ready(row.get(m, ""))
        return "" if v is None else v

    with (eval_dir / "score_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "baseline_train", "train_after_unlearning",
                                               "baseline_test", "test_after_unlearning"])
        writer.writeheader()
        for m in metrics:
            writer.writerow({
                "metric": m,
                "baseline_train": _baseline_for_metric(baselines, m, split="train",
                                                       eval_mode=train_eval),
                "train_after_unlearning": cell(train_row, m),
                "baseline_test": _baseline_for_metric(baselines, m, split="test",
                                                      eval_mode=train_eval),
                "test_after_unlearning": cell(test_row, m),
            })


__all__ = ["RunRecorder", "collect_baseline_values", "write_json"]
