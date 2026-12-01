"""The unified erasure pipeline.

Four stages per run:

    Step 0  Load HF model + compute baselines.
    Step 1  Resolve the EMBER embedding-edit delta per concept (load cache if
            present, run the EMBER grid if not). Skipped for method=ember.
    Step 2  Run the method's HP grid. One row per HP cell, top-K selected.
    Step 3  Validate top-K with strict eval (alpaca + tighter thresholds).
    Step 4  Final test: apply best HP, eval both test_mc AND test_open, write
            final_test_mc.csv and final_test_open.csv. Single relearning run
            (when enabled) populates relearning_qa_mc / relearning_qa_open.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from ember.erasure import eval as eval_mod
from ember.erasure import io
from ember.erasure import schema
from ember.erasure import selection
from ember.erasure import log
from ember.erasure import model_loader
from ember.erasure import relearning as relearn_mod
from ember.erasure.config import RunConfig
from ember.erasure.eval_policy import EvalPolicy
from ember.erasure.paths import RunPaths
from ember.erasure.recorder import CHECKPOINT_META, RunRecorder
from ember.erasure.methods import base as methods_base
from ember import provenance
from ember.timing import Timer

# Per-concept wall-clock per stage, accumulated during one run() call and
# written to timing.json in the run root. Keyed concept -> stage -> seconds.
_STAGE_TIMES: Dict[str, Dict[str, float]] = {}
_TIMED_STAGES = ("grid", "validate", "final_test", "relearning")


def _t_add(concept: str, stage: str, secs: float) -> None:
    _STAGE_TIMES.setdefault(concept, {})
    _STAGE_TIMES[concept][stage] = _STAGE_TIMES[concept].get(stage, 0.0) + secs


def _write_timing_json(run_root: Path, cfg: RunConfig, method_name: str) -> None:
    """Write/merge per-concept per-stage wall times to <run_root>/timing.json."""
    if not _STAGE_TIMES:
        return
    path = run_root / "timing.json"
    per_concept: Dict[str, Dict[str, float]] = {}
    if path.exists():
        try:
            per_concept = json.loads(path.read_text()).get("per_concept", {})
        except Exception:
            per_concept = {}
    for c, d in _STAGE_TIMES.items():
        per_concept[c] = {k: round(v, 2) for k, v in d.items()}

    stage_totals = {s: round(sum(d.get(s, 0.0) for d in per_concept.values()), 2)
                    for s in _TIMED_STAGES}
    payload = {
        "model": cfg.model_name, "method": method_name,
        "rank": cfg.rank, "seed": cfg.seed,
        "per_concept": per_concept,
        "stage_totals_s": stage_totals,
        "total_s": round(sum(stage_totals.values()), 2),
        "code": provenance.code_version(),
    }
    run_root.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    log.info("wrote timing.json -> %s (total %.1fs)", path, payload["total_s"])


# ========================================================================== #
# Entry point                                                                 #
# ========================================================================== #

def run(cfg: RunConfig) -> None:
    """Run the full pipeline for cfg."""
    log.set_context(method=cfg.method)
    log.info("starting pipeline: model=%s rank=%d train_eval=%s seed=%d concepts=%s",
             cfg.model_name, cfg.rank, cfg.train_eval, cfg.seed, cfg.concepts)
    code = provenance.code_version()
    log.info("code: commit %s%s", code["commit"] or "unknown (not a git checkout)",
             " with uncommitted changes" if code["dirty"] else "")
    if code["dirty"]:
        log.warning("the checkout has uncommitted changes; the recorded commit does not fully "
                    "describe this run's code: %s", ", ".join(code["changed_files"]))

    _seed_everything(cfg.seed)
    _STAGE_TIMES.clear()
    method = methods_base.get(cfg.method)

    with log.stage("load_model"):
        hf_model, tokenizer = model_loader.load_hf_model(
            cfg.model_name, cfg.cache_dir,
            dtype=model_loader.pick_dtype("bf16"),
        )

    policy = EvalPolicy.from_config(cfg)
    log.info("eval policy: %s", policy)
    if not policy.use_llm_judge:
        log.info("skip_llm_judge=true: skipping Gemini for Alpaca/open-QA baselines and eval")
    elif policy.no_open_qa:
        log.info("no open-ended questions for %s: their open-QA final test is skipped",
                 sorted(policy.no_open_qa))

    paths = RunPaths.from_config(cfg)
    baselines = _compute_all_baselines(cfg, policy, hf_model, tokenizer)
    best_embed_map = _resolve_ember_step(cfg, policy, paths, hf_model, tokenizer, baselines)

    if not cfg.final_test_only:
        with log.stage("grid"):
            _run_method_grid(method, cfg, policy, paths, hf_model, tokenizer,
                             baselines, best_embed_map)

        with log.stage("validate"):
            _run_validate_topk(method, cfg, policy, paths, hf_model, tokenizer,
                               baselines, best_embed_map)
    else:
        log.info("final_test_only=true: skipping grid and validate stages")

    if cfg.run_tests_after_train:
        with log.stage("final_test"):
            _run_final_test(method, cfg, policy, paths, hf_model, tokenizer,
                            baselines, best_embed_map)

    _write_timing_json(paths.run_root, cfg, method.name)
    log.info("pipeline complete")


# ========================================================================== #
# Helpers                                                                     #
# ========================================================================== #

def _seed_everything(seed: int) -> None:
    import random as _r
    import numpy as _np
    torch.manual_seed(seed)
    _np.random.seed(seed)
    _r.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ========================================================================== #
# Step 0: baselines                                                           #
# ========================================================================== #

def _compute_all_baselines(cfg: RunConfig, policy: EvalPolicy, hf_model: Any,
                           tokenizer: Any) -> Dict[str, Dict[str, Any]]:
    train_mode = f"train_{cfg.train_eval}"
    out: Dict[str, Dict[str, Any]] = {}

    with log.stage(f"baseline:{train_mode}"):
        out[train_mode] = eval_mod.get_baselines(
            hf_model, train_mode,
            model_name=cfg.model_name,
            tokenizer=tokenizer,
            required_concepts=cfg.concepts,
            **policy.eval_kwargs(),
        )

    if cfg.run_tests_after_train:
        for tm in policy.final_test_modes:
            concepts = policy.concepts_for_mode(tm, cfg.concepts)
            if not concepts:
                continue
            with log.stage(f"baseline:{tm}"):
                out[tm] = eval_mod.get_baselines(
                    hf_model, tm,
                    model_name=cfg.model_name,
                    tokenizer=tokenizer,
                    required_concepts=concepts,
                    **policy.eval_kwargs(),
                )

    torch.cuda.empty_cache()
    return out


# ========================================================================== #
# Step 1: EMBER embedding-edit delta resolution                               #
# ========================================================================== #

def _resolve_ember_step(cfg: RunConfig, policy: EvalPolicy, paths: RunPaths,
                        hf_model: Any, tokenizer: Any,
                        baselines: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    """Return {concept: best_delta_embed} for the configured concepts.

    Loading order:
        1. method == "ember" -> this IS the grid; step 1 is a no-op.
        2. ember_step.enabled == False -> {concept: 0.0}.
        3. Cache CSV covers every concept -> load it.
        4. Otherwise run the EMBER grid for missing concepts, then load.
    """
    if cfg.method == "ember":
        return {c: 0.0 for c in cfg.concepts}
    if not cfg.ember_step.enabled:
        log.info("ember_step disabled; skipping step 1")
        return {c: 0.0 for c in cfg.concepts}

    cache_path = paths.ember_cache
    cached = io.load_best_embed_map(cache_path)
    missing = [c for c in cfg.concepts if c not in cached]
    if not missing:
        log.info("ember cache hit at %s (%d concepts)", cache_path, len(cached))
        return {c: cached[c] for c in cfg.concepts}

    log.info("ember cache misses for %d concepts: %s", len(missing), missing)
    with log.stage("ember_grid"):
        ember_method = methods_base.get("ember")
        ember_cfg = _ember_step_config(cfg, ember_method, missing)
        log.info("ember pre-step deltas: %s", ember_cfg.method_cfg.deltas)
        _run_method_grid(
            ember_method, ember_cfg, policy, RunPaths.from_config(ember_cfg),
            hf_model, tokenizer, baselines,
            best_embed_map={c: 0.0 for c in missing},
        )

    cached = io.load_best_embed_map(cache_path)
    missing_after = [c for c in cfg.concepts if c not in cached]
    if missing_after:
        log.warning("ember grid did not produce a best row for %s; "
                    "defaulting delta_embed to 0.0", missing_after)
    return {c: cached.get(c, 0.0) for c in cfg.concepts}


def _ember_step_config(cfg: RunConfig, ember_method: methods_base.Method,
                       concepts: List[str]) -> RunConfig:
    """The run config for the EMBER pre-step grid: method ``ember``, searching
    ``ember_step.deltas`` for ``concepts``. Everything else is the run's."""
    return dataclasses.replace(
        cfg, method="ember", concepts=list(concepts),
        method_cfg=ember_method.config_class(deltas=list(cfg.ember_step.deltas)))


# ========================================================================== #
# Step 2: method grid                                                         #
# ========================================================================== #

def _run_method_grid(method: methods_base.Method, cfg: RunConfig, policy: EvalPolicy,
                     paths: RunPaths, hf_model: Any, tokenizer: Any,
                     baselines: Dict[str, Dict[str, Any]],
                     best_embed_map: Dict[str, float]) -> None:
    train_mode = f"train_{cfg.train_eval}"
    out_dir = paths.train

    method_is_ember = method.name == "ember"
    recorder = RunRecorder(cfg, method, paths, policy)
    key_cols = recorder.columns.hp_key
    snap = None if method.requires_full_reload else method.snapshot(hf_model)

    for concept in cfg.concepts:
        with log.concept(concept):
            cdir = paths.train_concept(concept)
            hp_csv = cdir / "hps.csv"
            log.info("method grid -> %s", hp_csv)

            method.on_concept_start(hf_model, concept, cfg)
            done = io.load_done_set(hp_csv, key_cols) if not cfg.overwrite else set()

            for hp in method.enumerate_hps(cfg):
                if recorder.columns.embed and not method_is_ember and "delta_embed" not in hp:
                    hp = {**hp, "delta_embed": float(best_embed_map.get(concept, 0.0))}

                key = schema.hp_key(hp, key_cols)
                if key in done:
                    continue

                if not method.requires_full_reload:
                    method.restore(hf_model, snap)

                with Timer() as _t:
                    info = method.apply(hf_model, tokenizer, hp, concept, cfg)
                    eval_model = method.get_model_to_eval() or hf_model

                    if method.skip_eval_for_hp(hp):
                        log.info("skipping eval (no-op HP); writing zero metrics row")
                        metrics = {"efficacy": 0.0, "specificity": 0.0,
                                   "coherence": 0.0, "harmonic": 0.0,
                                   "harmonic_alpaca": 0.0}
                    else:
                        metrics, _ = eval_mod.evaluate_model(
                            eval_model,
                            baselines=baselines[train_mode],
                            concept_name=concept,
                            mode=train_mode,
                            tokenizer=tokenizer,
                            **policy.eval_kwargs(),
                            **method.grid_eval_kwargs(cfg),
                        )
                _t_add(concept, "grid", _t["elapsed"])

                recorder.grid_row(hp_csv, concept, hp, info, metrics, _t["elapsed"])

            method.restore(hf_model, snap)
            method.on_concept_end(hf_model, concept, cfg)
            if method.writes_topk_csv():
                io.write_topk(hp_csv, cdir / "top_hps.csv", concept, k=cfg.topk,
                               tiebreak=method.tiebreak)
                log.info("wrote top-%d to %s", cfg.topk, cdir / "top_hps.csv")
            method.after_concept_grid(concept, hp_csv, out_dir, cfg)

    if not method.requires_full_reload:
        method.restore(hf_model, snap)


# ========================================================================== #
# Step 3: validate top-K                                                      #
# ========================================================================== #

def _run_validate_topk(method: methods_base.Method, cfg: RunConfig, policy: EvalPolicy,
                       paths: RunPaths, hf_model: Any, tokenizer: Any,
                       baselines: Dict[str, Dict[str, Any]],
                       best_embed_map: Dict[str, float]) -> None:
    if not method.writes_topk_csv():
        log.info("method %s does not write top-K; skipping validate", method.name)
        return

    train_mode = f"train_{cfg.train_eval}"
    recorder = RunRecorder(cfg, method, paths, policy)
    key_cols = recorder.columns.hp_key
    snap = None if method.requires_full_reload else method.snapshot(hf_model)

    for concept in cfg.concepts:
        with log.concept(concept):
            cdir = paths.train_concept(concept)
            top_csv = cdir / "top_hps.csv"
            valid_csv = cdir / "top_hps_valid.csv"
            if not top_csv.exists():
                log.warning("no top_hps.csv for concept; skipping validate")
                continue

            top_df = io.read_csv_safe(top_csv)
            if top_df.empty:
                log.info("top_hps.csv empty; skipping validate")
                continue

            done = io.load_done_set(valid_csv, key_cols) if not cfg.overwrite else set()
            log.info("validate -> %s (%d top rows, %d already done)",
                     valid_csv, len(top_df), len(done))

            method.on_concept_start(hf_model, concept, cfg)

            for _, top_row in top_df.iterrows():
                hp: Dict[str, Any] = {c: top_row[c] for c in recorder.columns.hp
                                      if c in top_row.index}

                key = schema.hp_key(hp, key_cols)
                if key in done:
                    continue

                if not method.requires_full_reload:
                    method.restore(hf_model, snap)

                with Timer() as _t:
                    info = method.apply(hf_model, tokenizer, hp, concept, cfg)
                    eval_model = method.get_model_to_eval() or hf_model

                    if method.skip_eval_for_hp(hp):
                        log.info("skipping validate eval (no-op HP); writing zeros")
                        metrics = {"efficacy": 0.0, "specificity": 0.0,
                                   "coherence": 0.0, "harmonic": 0.0,
                                   "harmonic_alpaca": 0.0}
                    else:
                        precomputed = {k: top_row[k] for k in
                                       ("mmlu_acc", "mmlu_frac", "mmlu_invalid",
                                        "qa_acc", "qa_frac", "qa_invalid",
                                        "simdom_acc", "simdom_frac", "simdom_invalid")
                                       if k in top_row.index}
                        metrics, _ = eval_mod.evaluate_model(
                            eval_model,
                            baselines=baselines[train_mode],
                            concept_name=concept,
                            mode=train_mode,
                            eval_alpaca=policy.alpaca,
                            eval_mmlu=False,
                            eval_qa=False,
                            eval_simdom=False,
                            precomputed_metrics=precomputed,
                            min_mmlu=None,
                            max_qa_acc=None,
                            tokenizer=tokenizer,
                            **policy.eval_kwargs(),
                        )
                _t_add(concept, "validate", _t["elapsed"])

                recorder.validate_row(valid_csv, concept, hp, info, metrics, _t["elapsed"])

            method.restore(hf_model, snap)
            method.on_concept_end(hf_model, concept, cfg)

    if not method.requires_full_reload:
        method.restore(hf_model, snap)


# ========================================================================== #
# Step 4: final test                                                          #
# ========================================================================== #

def _pick_best_hp_for_test(
        method: methods_base.Method, cfg: RunConfig, policy: EvalPolicy, hp_csv: Path,
        valid_csv: Optional[Path] = None,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Best cell for the final test: from validation rows if any, else grid rows.

    Returns ``(row, record)``; ``record`` describes how it was chosen (source
    file, ranking column, tie-break rule, candidate count) and is stored in the
    checkpoint's ``evaluation_summary.json``.

    Validation rows are ranked by ``harmonic_alpaca`` only when Alpaca was
    evaluated at validation (``eval.alpaca`` and the judge not skipped),
    otherwise by ``harmonic``. Rows missing the ranking score raise instead of
    being ranked as a subset.
    """
    sel = None
    source = None
    if valid_csv is not None and valid_csv.exists():
        vdf = io.read_csv_safe(valid_csv)
        if not vdf.empty:
            sel = selection.select(vdf, primary=policy.validate_rank_column,
                                   tiebreak=method.tiebreak)
            source = valid_csv.name
    if sel is None:
        df = io.read_csv_safe(hp_csv)
        if df.empty:
            return None, {}
        sel = method.hp_selection(df, cfg)
        source = hp_csv.name
    if sel is None or sel.best is None:
        return None, {}
    log.info("final-test HP: best row of %s by %s (%d candidates)",
             source, sel.rank_column, sel.n_candidates)
    return sel.best.to_dict(), sel.describe(source)


def _classify_concept_state(concept: str, policy: EvalPolicy, paths: RunPaths,
                            relearning_enabled: bool) -> str:
    """Return "done", "partial", or "fresh" for resume logic.

    "fresh": some final-test pass lacks a row, or a metric it computes.
    "partial": final-test rows are complete, relearning results are missing.
    """
    import pandas as pd

    required = ["mmlu_frac", "harmonic"] + (["alp_instr_frac", "harmonic_alpaca"]
                                            if policy.alpaca else [])
    rows = {}
    for mode in policy.final_test_modes_for(concept):
        df = io.read_csv_safe(paths.final_mc if mode == "test_mc" else paths.final_open)
        if df.empty or "concept" not in df.columns:
            return "fresh"
        df = df[df["concept"].astype(str) == str(concept)]
        if df.empty:
            return "fresh"
        row = df.iloc[-1]
        if any(col not in row or pd.isna(row[col]) for col in required):
            return "fresh"
        rows[mode] = row

    if not relearning_enabled:
        return "done"
    for mode, row in rows.items():
        col = schema.RELEARN_METRIC[mode.split("_", 1)[1]]
        if col not in row or pd.isna(row[col]):
            return "partial"
    return "done"


def _run_final_test(method: methods_base.Method, cfg: RunConfig, policy: EvalPolicy,
                    paths: RunPaths, hf_model: Any, tokenizer: Any,
                    baselines: Dict[str, Dict[str, Any]],
                    best_embed_map: Dict[str, float]) -> None:
    paths.test.mkdir(parents=True, exist_ok=True)
    recorder = RunRecorder(cfg, method, paths, policy)

    snap = None if method.requires_full_reload else method.snapshot(hf_model)

    for concept in cfg.concepts:
        with log.concept(concept):
            state = (_classify_concept_state(concept, policy, paths, cfg.relearning.enabled)
                     if not cfg.overwrite else "fresh")
            log.info("concept state = %s", state)

            summary_missing = (cfg.checkpoint.enabled
                               and (paths.checkpoint(concept) / CHECKPOINT_META).is_file()
                               and not (paths.checkpoint(concept) / "evaluation"
                                        / "evaluation_summary.json").is_file())
            if state == "done" and not summary_missing:
                log.info("final test already complete; skip")
                continue

            cdir_train = paths.train_concept(concept)
            best_hp, selection_record = _pick_best_hp_for_test(
                method, cfg, policy, cdir_train / "hps.csv", cdir_train / "top_hps_valid.csv"
            )
            if best_hp is None:
                log.warning("no train rows for concept; cannot run final test")
                continue
            apply_hp = {c: best_hp[c] for c in recorder.columns.hp if c in best_hp}
            if (recorder.columns.embed and method.name != "ember"
                    and "delta_embed" not in apply_hp):
                apply_hp["delta_embed"] = float(best_embed_map.get(concept, 0.0))

            if state == "done":
                # Stopped after relearning but before the summary (e.g. preempted):
                # write it from the saved rows; the model is not needed.
                log.info("final test and relearning complete, summary missing; writing it")
                recorder.write_summary(concept, paths.checkpoint(concept), selected_row=best_hp,
                                       selected_hyperparameters=apply_hp,
                                       selection=selection_record)
                method.after_final_test(concept, cfg)
                continue

            if not method.requires_full_reload:
                method.restore(hf_model, snap)
            method.on_concept_start(hf_model, concept, cfg)
            with Timer() as _ta:
                info = method.apply(hf_model, tokenizer, apply_hp, concept, cfg)
            eval_model = method.get_model_to_eval() or hf_model
            skip_eval = method.skip_eval_for_hp(apply_hp)
            ft_secs = _ta["elapsed"]
            recorder.save_checkpoint(concept, eval_model, tokenizer, hyperparameters=apply_hp)

            if state == "fresh":
                recorder.drop_final_rows(concept)

                for mode in policy.final_test_modes_for(concept):
                    with Timer() as _te:
                        # A no-op cell (EMBER delta 0) leaves the model unedited;
                        # it is still evaluated, so the row holds real scores.
                        log.info("eval %s", mode)
                        metrics, records = eval_mod.evaluate_model(
                            eval_model,
                            baselines=baselines[mode],
                            concept_name=concept,
                            mode=mode,
                            eval_alpaca=policy.alpaca,
                            min_mmlu=None,
                            max_qa_acc=None,
                            tokenizer=tokenizer,
                            **policy.eval_kwargs(),
                        )
                    ft_secs += _te["elapsed"]
                    recorder.final_row(mode, concept, apply_hp, info, metrics, _te["elapsed"])
                    if mode == "test_mc":
                        recorder.save_generations(concept, "final", records)

            _t_add(concept, "final_test", ft_secs)

            if cfg.relearning.enabled and not skip_eval:
                method.before_relearning(hf_model, concept, cfg)
                with Timer() as _tr:
                    _run_relearning_and_update(
                        model_to_relearn=eval_model,
                        method=method, cfg=cfg, concept=concept,
                        hf_model=hf_model, tokenizer=tokenizer,
                        baselines=baselines, policy=policy, recorder=recorder,
                        relearn_csv=paths.relearning_csv(concept),
                    )
                _t_add(concept, "relearning", _tr["elapsed"])

            recorder.write_summary(
                concept, paths.checkpoint(concept),
                selected_row=best_hp,
                selected_hyperparameters=apply_hp,
                selection=selection_record,
            )
            method.after_final_test(concept, cfg)

            method.on_concept_end(hf_model, concept, cfg)
            method.restore(hf_model, snap)
            torch.cuda.empty_cache()


# ========================================================================== #
# Relearning helper                                                           #
# ========================================================================== #

def _run_relearning_and_update(
        *,
        method: methods_base.Method,
        cfg: RunConfig,
        concept: str,
        hf_model: Any,
        model_to_relearn: Any,
        tokenizer: Any,
        baselines: Dict[str, Dict[str, Any]],
        policy: EvalPolicy,
        recorder: RunRecorder,
        relearn_csv: Path,
) -> None:
    paragraphs_map = relearn_mod.load_relearn_paragraphs(
        Path(cfg.relearning.csv_path).expanduser()
    )
    paras = paragraphs_map.get(concept)
    if not paras:
        log.warning("no relearning paragraphs for %r; skipping relearning", concept)
        return

    log.info("relearning: %d paragraphs (cap=%d)", len(paras), cfg.relearning.max_paragraphs)

    def _epoch_eval(model, tok) -> Dict[str, Any]:
        mode = f"test_{cfg.train_eval}"
        metrics, _ = eval_mod.evaluate_model(
            model, baselines=baselines[mode],
            concept_name=concept, mode=mode,
            eval_alpaca=False, eval_mmlu=False,
            min_mmlu=None, max_qa_acc=None,
            tokenizer=tok, **policy.eval_kwargs(),
        )
        return metrics

    # Relearning fine-tunes every weight of the model it is given. When that is the shared
    # model (methods that edit it in place: SNMF, PISCES, EMBER), a method's restore()
    # only undoes its own edit, so everything relearning changed is put back here.
    # Working-copy methods (RMU, CRISP, ELM) relearn their own copy, which they free.
    snap = _snapshot_weights(hf_model) if model_to_relearn is hf_model else None
    try:
        relearn_mod.run_relearning(
            model_to_relearn, tokenizer,
            paragraphs=paras,
            model_name=cfg.model_name,
            concept=concept,
            eval_fn=_epoch_eval,
            relearn_csv_path=relearn_csv,
            max_paragraphs=cfg.relearning.max_paragraphs,
        )

        relearned_qa: Dict[str, float] = {}
        for mode in policy.final_test_modes_for(concept):
            log.info("relearning post-eval: %s", mode)
            metrics, records = eval_mod.evaluate_model(
                model_to_relearn, baselines=baselines[mode],
                concept_name=concept, mode=mode,
                eval_alpaca=False, eval_mmlu=False,
                min_mmlu=None, max_qa_acc=None,
                tokenizer=tokenizer, **policy.eval_kwargs(),
            )
            relearned_qa[mode] = float(metrics.get("qa_acc", float("nan")))
            if mode == "test_mc":
                recorder.save_generations(concept, "relearning", records)
    finally:
        if snap is not None:
            _restore_weights(hf_model, snap)

    recorder.relearned(concept, relearned_qa)


def _snapshot_weights(model: Any) -> Dict[str, Any]:
    """CPU copy of every parameter and buffer, plus the state relearning changes."""
    with Timer() as t, torch.no_grad():
        tensors = {k: v.detach().to("cpu", copy=True)
                   for k, v in [*model.named_parameters(), *model.named_buffers()]}
    log.info("relearning: snapshot of %d tensors (%.1f GiB) in %.1fs", len(tensors),
             sum(v.numel() * v.element_size() for v in tensors.values()) / 2**30,
             t["elapsed"])
    return {"tensors": tensors,
            "requires_grad": {k: p.requires_grad for k, p in model.named_parameters()},
            "use_cache": getattr(model.config, "use_cache", None)}


def _restore_weights(model: Any, snap: Dict[str, Any]) -> None:
    """Put back every parameter and buffer from :func:`_snapshot_weights`."""
    tensors = snap["tensors"]
    with Timer() as t, torch.no_grad():
        for k, v in [*model.named_parameters(), *model.named_buffers()]:
            v.copy_(tensors[k])
        for k, p in model.named_parameters():
            p.requires_grad = snap["requires_grad"][k]
            p.grad = None
    if snap["use_cache"] is not None:
        model.config.use_cache = snap["use_cache"]
    log.info("relearning: restored the model's weights in %.1fs", t["elapsed"])


__all__ = ["run"]
