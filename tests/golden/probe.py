"""Observable behaviour of every committed run config (golden-fixture probe).

``observe(path)`` returns what the code currently does with one config, using
only CPU work (no model is loaded):

  resolved    the fully resolved RunConfig (after load_yaml + validate)
  cells       the grid cells the method enumerates, in order
  keys        the resume key of each cell (as the pipeline builds it)
  paths       run root, train / test / checkpoint folders, relearning CSV and
              EMBER best-delta cache for a reference concept
  columns     CSV column sets of the grid, validation and final-test stages
  data        SHA-256 of the exact forget / retain text (RMU, CRISP) for a few
              concepts, plus counts

This file is the *only* place allowed to follow internal API changes during
the Phase 2 refactor (renamed functions, moved modules). The fixtures it is
compared against (tests/golden/fixtures/) change only in commits that change
behaviour on purpose, and those commits say so.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parents[2]
REFERENCE_CONCEPT = "Golf"
DATA_CONCEPTS = ("Golf", "Republic of Ireland", "wmdp-cyber")
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"


def run_config_paths() -> List[str]:
    """Committed YAMLs that are run configs (have ``method``, directly or via ``extends:``)."""
    out = []
    for f in sorted(glob.glob(str(ROOT / "configs" / "**" / "*.yaml"), recursive=True)):
        d = yaml.safe_load(Path(f).read_text()) or {}
        if isinstance(d, dict) and ("method" in d or "extends" in d):
            out.append(str(Path(f).relative_to(ROOT)))
    from ember.reproduce import cells
    out += [f"{REPRODUCE_PREFIX}{method}/{model}/{concept}" for method, model, concept in cells()]
    return out


REPRODUCE_PREFIX = "reproduce:"


def fixture_path(config_path: str) -> Path:
    name = config_path.removeprefix(REPRODUCE_PREFIX).replace(" ", "_").lower() \
        if config_path.startswith(REPRODUCE_PREFIX) else config_path
    prefix = "reproduce__" if config_path.startswith(REPRODUCE_PREFIX) else ""
    return FIXTURE_DIR / (prefix + name.replace("/", "__").removesuffix(".yaml") + ".json")


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, float) and math.isnan(x):
        return "NaN"
    if isinstance(x, Path):
        return str(x)
    return x


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False).encode()).hexdigest()


def _count_texts(x: Any) -> int:
    """Number of strings in a (possibly nested / batched) list."""
    return 1 if isinstance(x, str) else sum(_count_texts(v) for v in x)


def _rel(p: Path) -> str:
    p = Path(p)
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def _data(cfg: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for concept in DATA_CONCEPTS:
        if cfg.method == "rmu":
            from ember.erasure.methods.rmu import _build_rmu_data
            forget, retain = _build_rmu_data(concept, cfg.method_cfg.min_len, cfg.method_cfg.max_len,
                                             cfg.method_cfg.batch_size, seed=int(cfg.seed))
        elif cfg.method == "crisp":
            from ember.erasure.methods.crisp import _build_crisp_data
            forget, retain = _build_crisp_data(concept, cfg.method_cfg.max_len, int(cfg.seed),
                                               truncate_len=int(cfg.method_cfg.truncate_len or 0))
        else:
            return out
        out[concept] = {"forget_sha256": _sha(forget), "retain_sha256": _sha(retain),
                        "n_forget": _count_texts(forget), "n_retain": _count_texts(retain)}
    return out


def observe(config_path: str) -> Dict[str, Any]:
    # RunConfig.validate() only checks that a Gemini key is *set* for open-QA
    # configs; nothing here calls Gemini.
    os.environ.setdefault("GOOGLE_API_KEY", "golden-fixture-placeholder")
    from ember.erasure.eval_policy import EvalPolicy
    from ember.erasure.paths import RunPaths
    from ember.erasure.schema import RunColumns, hp_key
    from ember.erasure.config import load_yaml
    from ember.erasure.methods.base import get

    if config_path.startswith(REPRODUCE_PREFIX):
        from ember.reproduce import resolve
        method, model, concept = config_path.removeprefix(REPRODUCE_PREFIX).split("/", 2)
        cfg = resolve(f"{method}/{model}", concept)
    else:
        cfg = load_yaml(ROOT / config_path)
    if not cfg.concepts:
        cfg.concepts = [REFERENCE_CONCEPT]
    cfg.validate()
    method = get(cfg.method)

    run_columns = RunColumns.for_run(method, cfg, EvalPolicy.from_config(cfg))
    cells = [dict(c) for c in method.enumerate_hps(cfg)]
    key_cols = run_columns.hp_key
    keys = []
    for c in cells:
        hp = dict(c)
        if run_columns.embed and method.name != "ember" and "delta_embed" not in hp:
            hp["delta_embed"] = 0.0  # placeholder for the EMBER step's per-concept delta
        keys.append(list(hp_key(hp, key_cols)))

    run_paths = RunPaths.from_config(cfg)
    paths = {
        "run_root": _rel(run_paths.run_root),
        "train_dir": _rel(run_paths.train),
        "test_dir": _rel(run_paths.test),
        "relearning_csv": _rel(run_paths.relearning_csv(REFERENCE_CONCEPT)),
        "checkpoint_dir": _rel(run_paths.checkpoint(REFERENCE_CONCEPT)),
        "ember_cache": _rel(run_paths.ember_cache),
        "generations_final_test_mc": _rel(run_paths.generations(REFERENCE_CONCEPT, "final")),
        "generations_relearning_qa_mc": _rel(run_paths.generations(REFERENCE_CONCEPT, "relearning")),
    }
    columns = {
        "grid": run_columns.grid,
        "validate": run_columns.validate,
        "final_test": run_columns.final,
        "hp_key": list(key_cols),
    }
    return _jsonable({
        "config": config_path,
        "resolved": cfg.to_dict(),
        "cells": cells,
        "keys": keys,
        "paths": paths,
        "columns": columns,
        "data": _data(cfg),
    })
