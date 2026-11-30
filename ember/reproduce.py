"""Reproduce a selected hyperparameter cell, resolved from one table at run time.

``configs/reproduce/selected_hyperparameters.yaml`` holds the cell chosen for
every (model, method, concept) of the paper runs, with the scores it got.
A reproduce run pins the method's base config (``configs/<method>_<model>.yaml``)
to that single cell: ``topk: 1``, a one-cell grid, local features and a saved
checkpoint. Nothing is generated into ``configs/``.

Run one cell::

    python -m ember.run_erasure --reproduce snmf/gemma --concepts Golf

List the table, or write the resolved configs as ``extends:`` overlays to
inspect them::

    python -m ember.reproduce list
    python -m ember.reproduce export --out /tmp/reproduce_configs
"""
from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import yaml

from ember.erasure.config import RunConfig, config_from_dict, load_raw

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "configs" / "reproduce" / "selected_hyperparameters.yaml"

MODELS: Dict[str, Tuple[str, str, int]] = {
    # key: (table key, HF model, default rank)
    "gemma": ("Gemma", "google/gemma-2-2b-it", 100),
    "llama": ("Llama", "meta-llama/Llama-3.1-8B-Instruct", 200),
}
METHODS: Dict[str, str] = {"pisces": "PISCES", "rmu": "RMU", "crisp": "CRISP", "snmf": "SNMF"}
TRAIN_EVAL: Dict[str, str] = {"pisces": "open", "rmu": "mc", "crisp": "mc", "snmf": "mc"}


def load_table(path: Path = TABLE) -> Dict[str, Any]:
    tree = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(tree, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return tree


def cells(path: Path = TABLE) -> Iterator[Tuple[str, str, str]]:
    """``(method, model, concept)`` for every cell in the table."""
    tree = load_table(path)
    for model, (model_key, _, _) in MODELS.items():
        for method, method_key in METHODS.items():
            for concept, payload in (tree.get(model_key, {}).get(method_key, {}) or {}).items():
                if (payload or {}).get("hyperparameters"):
                    yield method, model, concept


def _parse_target(target: str) -> Tuple[str, str]:
    try:
        method, model = target.lower().split("/")
    except ValueError:
        raise ValueError(f"--reproduce expects METHOD/MODEL (e.g. snmf/gemma), got {target!r}")
    if method not in METHODS or model not in MODELS:
        raise ValueError(f"--reproduce: unknown {target!r}; methods {sorted(METHODS)}, "
                         f"models {sorted(MODELS)}")
    return method, model


def selected_cell(method: str, model: str, concept: str, path: Path = TABLE) -> Dict[str, Any]:
    tree = load_table(path)
    by_concept = tree.get(MODELS[model][0], {}).get(METHODS[method], {}) or {}
    if concept not in by_concept:
        raise ValueError(f"No selected cell for {method}/{model}/{concept!r} in {path}; "
                         f"concepts: {sorted(by_concept)}")
    return by_concept[concept]["hyperparameters"]


def base_config_path(method: str, model: str) -> Path:
    return ROOT / "configs" / f"{method}_{model}.yaml"


# ========================================================================== #
# Pinning                                                                     #
# ========================================================================== #

def _feature_selection(base: Dict[str, Any], hp: Dict[str, Any]) -> Dict[str, Any]:
    block = dict(base.get("feature_selection") or {})
    if hp.get("ratio_thresh") is not None:
        block["ratio_thresh"] = float(hp["ratio_thresh"])
    if hp.get("coverage_thresh") is not None:
        block["coverage_thresh"] = float(hp["coverage_thresh"])
    if hp.get("neurons_thresh") is not None:
        block["neurons_thresh"] = int(hp["neurons_thresh"])
    return block


def _ember_step(hp: Dict[str, Any]) -> Dict[str, Any]:
    enabled = bool(hp.get("embed_step_enabled", False))
    block: Dict[str, Any] = {"enabled": enabled}
    delta = float(hp.get("delta_embed", 0.0) or 0.0)
    if enabled and delta > 0.0:
        block["deltas"] = [delta]
    return block


def _method_block(method: str, hp: Dict[str, Any], block: Dict[str, Any]) -> Dict[str, Any]:
    """The base config's method section, pinned to the selected cell."""
    if method == "pisces":
        block["ks"] = [float(hp["k_pisces"])]
        block["values"] = [float(hp["value_pisces"])]
    elif method == "rmu":
        block["lr_grid"] = [float(hp["lr"])]
        block["alpha_grid"] = [float(hp["alpha"])]
        block["steering_grid"] = [float(hp["steering"])]
        block["update_settings"] = [{
            "setting_name": str(hp["setting_name"]),
            "layer_id": int(float(hp["layer_id"])),
            "layer_ids": str(hp["layer_ids"]),
        }]
    elif method == "crisp":
        block["k_features_grid"] = [int(hp["k_features"])]
        block["alpha_grid"] = [float(hp["alpha"])]
        block["lr_grid"] = [float(hp["lr"])]
        block["layer_ranges"] = [[int(hp["layer_lo"]), int(hp["layer_hi"]), int(hp["layer_step"])]]
        if "num_epochs" in hp:
            block["num_epochs"] = int(hp["num_epochs"])
        if "lora_rank" in hp:
            block["lora_rank"] = int(hp["lora_rank"])
    elif method == "snmf":
        block["w_mode"] = str(hp.get("w_mode", block.get("w_mode", "both")))
        block["feature_source"] = str(hp.get("feature_source", block.get("feature_source", "all")))
        block["in_deltas"] = [float(hp["delta_in"])]
        block["out_deltas"] = [float(hp["delta_out"])]
        block["layer_ranges_in"] = [[int(hp["layer_lo_in"]), int(hp["layer_hi_in"])]]
        block["layer_ranges_out"] = [[int(hp["layer_lo_out"]), int(hp["layer_hi_out"])]]
    return block


def pinned_raw(method: str, model: str, concept: str, path: Path = TABLE) -> Dict[str, Any]:
    """The complete config mapping for one reproduce run."""
    hp = selected_cell(method, model, concept, path)
    base = load_raw(base_config_path(method, model))
    _, model_name, default_rank = MODELS[model]
    return {
        "method": method,
        "model_name": model_name,
        "rank": int(hp.get("rank", default_rank)),
        "seed": int(hp.get("seed", base.get("seed", 42))),
        "topk": 1,
        "run_tests_after_train": base.get("run_tests_after_train", True),
        "features_source": "local",
        "feature_selection": _feature_selection(base, hp),
        "ember_step": _ember_step(hp),
        method: _method_block(method, hp, copy.deepcopy(dict(base.get(method) or {}))),
        "eval": dict(base.get("eval") or {}),
        "relearning": dict(base.get("relearning") or {}),
        "checkpoint": {"enabled": True},
    }


def resolve(target: str, concept: str, path: Path = TABLE) -> RunConfig:
    """RunConfig for ``target`` (``METHOD/MODEL``) and ``concept``; the grid is one cell."""
    method, model = _parse_target(target)
    return config_from_dict(pinned_raw(method, model, concept, path),
                            source=f"reproduce {method}/{model}/{concept}")


# ========================================================================== #
# CLI: list / export                                                          #
# ========================================================================== #

def _diff(child: Dict[str, Any], parent: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in child.items():
        pv = parent.get(k, object())
        if isinstance(v, dict) and isinstance(pv, dict):
            d = _diff(v, pv)
            if d:
                out[k] = d
        elif v != pv:
            out[k] = v
    return out


def export(out_dir: Path, path: Path = TABLE) -> List[Path]:
    """Write every cell as an ``extends:`` overlay of its base config under ``out_dir``."""
    written = []
    for method, model, concept in cells(path):
        child = resolve(f"{method}/{model}", concept, path).to_dict()
        parent = config_from_dict(load_raw(base_config_path(method, model))).to_dict()
        target = out_dir / method / model / (concept.lower().replace(" ", "_") + ".yaml")
        target.parent.mkdir(parents=True, exist_ok=True)
        base = base_config_path(method, model).resolve()
        inside = ROOT in target.resolve().parents
        rel = os.path.relpath(base, target.parent.resolve()) if inside else str(base)
        header = (f"# Reproduce: {model} / {method} / {concept} "
                  f"(from {os.path.relpath(path, ROOT)})\n")
        body = yaml.safe_dump(_diff(child, parent), sort_keys=False, default_flow_style=None)
        target.write_text(f"{header}extends: {rel}\n{body}", encoding="utf-8")
        written.append(target)
    return written


def main(argv: List[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m ember.reproduce", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="Print every (method, model, concept) cell in the table.")
    ex = sub.add_parser("export", help="Write the resolved configs as extends: overlays.")
    ex.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.cmd == "list":
        for method, model, concept in cells():
            print(f"{method}/{model}\t{concept}\t{TRAIN_EVAL[method]}")
    else:
        paths = export(args.out)
        print(f"Wrote {len(paths)} config(s) under {args.out}")


if __name__ == "__main__":
    main()
