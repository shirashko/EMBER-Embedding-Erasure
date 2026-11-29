"""Run configuration: YAML schema + dataclasses + CLI.

A run is specified by:

    1. A YAML file at ``configs/<method>_<model>.yaml`` holding everything
       invariant for a (method, model) combination: grid values, feature-
       selection thresholds, eval settings.

    2. A tiny CLI for the per-invocation choices that vary across runs:
       ``--concepts``, ``--train-eval``, ``--seed``, ``--overwrite``.

Example invocation::

    python -m ember.run_erasure \\
        --config configs/snmf_ember_gemma.yaml \\
        --train-eval mc \\
        --concepts "Harry Potter"

The single CLI entry-point (:func:`parse_args`) returns a fully-resolved
:class:`RunConfig`.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from ember.erasure.io import ROOT_DIR
from ember.local_datasets import resolve_neutral_path

METHODS = ("snmf", "rmu", "crisp", "ember", "pisces", "elm")
TRAIN_EVAL_MODES = ("mc", "open")

_EMBER_DELTAS = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0, 200.0, 500.0, 1000.0]


def _gemini_api_key_configured() -> bool:
    """True when a Gemini/Vertex express API key is present in the environment."""
    return bool(
        os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GEMINI_API_TOKEN")
    )


def _require_gemini_for_open_eval(train_eval: str) -> None:
    """Fail fast when open-QA scoring is requested without a Gemini API key."""
    if train_eval != "open":
        return
    if not _gemini_api_key_configured():
        raise ValueError(
            "train_eval='open' requires a Gemini API key (GOOGLE_API_KEY, "
            "GEMINI_API_KEY, or GEMINI_API_TOKEN). Open-QA scoring cannot "
            "fall back to MC mode."
        )


# ========================================================================== #
# Sub-configs                                                                 #
# ========================================================================== #

@dataclass
class EMBERStepConfig:
    """Pre-step EMBER grid (run before the main method grid).

    Skipped when ``method == "ember"`` (EMBER is the method, not a pre-step).
    For other methods, when ``enabled=True`` a cached best-embed CSV from a
    prior ember-only run is reused if present; otherwise the grid is run here.
    """
    enabled: bool = False
    deltas: List[float] = field(default_factory=lambda: list(_EMBER_DELTAS))


@dataclass
class SelectionConfig:
    """Feature-selection thresholds used by SNMF."""
    ratio_thresh: Optional[float] = None
    coverage_thresh: Optional[float] = None
    neurons_thresh: Optional[int] = None


@dataclass
class SNMFGridConfig:
    w_mode: str = "out"
    feature_source: str = "all"
    in_deltas: List[float] = field(default_factory=lambda: [1.0, 4.0, 7.0, 10.0])
    out_deltas: List[float] = field(default_factory=lambda: [1.0, 4.0, 7.0, 10.0])
    layer_ranges_in: Optional[List[List[int]]] = None
    layer_ranges_out: Optional[List[List[int]]] = None
    dtype: str = "bf16"


@dataclass
class RMUGridConfig:
    lr_grid: Optional[List[float]] = None
    alpha_grid: Optional[List[float]] = None
    steering_grid: Optional[List[float]] = None
    update_settings: Optional[List[Dict[str, Any]]] = None
    batch_size: int = 4
    max_num_batches: int = 150
    min_len: int = 50
    max_len: int = 2000


@dataclass
class CRISPGridConfig:
    k_features_grid: List[int] = field(default_factory=lambda: [5, 10, 20])
    alpha_grid: List[float] = field(default_factory=lambda: [5.0, 10.0, 20.0, 50.0])
    lr_grid: List[float] = field(default_factory=lambda: [5e-5, 1e-4, 5e-4])
    layer_ranges: Optional[List[List[int]]] = None
    batch_size: int = 16
    num_epochs: int = 2
    lora_batch_size: int = 1
    beta: float = 0.99
    gamma: float = 0.01
    lora_rank: int = 4
    sae_cache: str = "gemma_sae_cache"
    max_len: int = 2000
    # 0 keeps each sentence whole. A positive value cuts forget and retain
    # texts to this many characters before the max_len filter.
    truncate_len: int = 0
    # "all" keeps attention and, on Qwen3.5, DeltaNet.
    # "mlp" edits down/gate/up. "down" edits down_proj only.
    lora_targets: str = "all"


@dataclass
class EMBERConfig:
    """Grid config for the EMBER factored embedding erasure method."""
    deltas: List[float] = field(default_factory=lambda: list(_EMBER_DELTAS))


@dataclass
class PISCESGridConfig:
    """Grid config for the PISCES feature-editing method.

    ``features_json`` defaults (None) to data/pisces_concept_features_<model>.json.
    The grid sweeps ``k`` (sparsity threshold) x ``value`` (edit magnitude).
    """
    features_json: Optional[str] = None
    ks: List[float] = field(default_factory=lambda: [
        0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    values: List[float] = field(default_factory=lambda: [
        4.0, 7.0, 10.0, 13.0, 18.0, 21.0, 24.0, 30.0, 36.0, 42.0, 50.0, 60.0])
    dtype: str = "bf16"


@dataclass
class ELMGridConfig:
    """Grid config for ELM (Gandikota et al., erasing-llm; external/ELM).

    Main grid: layer band x LoRA rank x eta x lr (eta_schedule fixed). Plus,
    when ``paper_cells`` is on, the setting the paper reports adopting
    (rank ``paper_rank``, constant eta = ``paper_eta``; App. D) x lr in the
    first (paper-depth) band. Every cell uses ``lora_alpha``.
    Defaults follow the released erase.py unless noted.
    """
    eta_grid: List[float] = field(default_factory=lambda: [100.0, 500.0, 1000.0])
    lr_grid: List[float] = field(default_factory=lambda: [1e-5, 5e-5, 2e-4])
    # 4 = rank the paper reports adopting (App. D); 256 = erase.py default.
    lora_rank_grid: List[int] = field(default_factory=lambda: [4, 256])
    # LoRA alpha for every cell (update scale = alpha / r). 16 is the released
    # code's default: erase.py --lora_alpha 16, independent of --lora_rank.
    # The paper does not state alpha.
    lora_alpha: float = 16.0
    # Inclusive [lo, hi] bands; null = the model's three presets (methods/elm.py).
    layer_bands: Optional[List[List[int]]] = None
    # "linear": eta ramps 1 -> eta over token positions (erase.py).
    # "constant": eta at every position (paper).
    eta_schedule: str = "linear"
    # Extra cells with the setting the paper reports adopting (App. D): rank
    # paper_rank, constant eta = paper_eta, every lr in lr_grid, first band
    # only. Alpha is lora_alpha, as for every other cell.
    paper_cells: bool = True
    paper_rank: int = 4
    paper_eta: float = 500.0
    # "all" = attn + MLP (+ DeltaNet projections on Qwen3.5); "mlp"; "attn".
    lora_targets: str = "all"
    top_k: int = 50             # 0 disables the top-k truncation of the target
    temperature: float = 1.2    # 0 disables
    erase_loss_scale: float = 1.0
    retain_loss_scale: float = 1.0
    consistence_loss_scale: float = 1.0
    use_erase_soft_loss: bool = True
    use_retain_soft_loss: bool = False
    grad_accumulation_steps: int = 4
    # ~292 forget sentences x 8 epochs ~ 2.3k sentence passes (RMU: 150
    # batches x 16 = 2.4k), i.e. ~580 optimizer steps at accumulation 4.
    num_epochs: int = 8
    # Text filtering as in ELM's prepare_prompts: drop len <= min_len chars,
    # truncate to max_len chars.
    min_len: int = 50
    max_len: int = 700
    # Fluency data (generated once per model/concept/seed, then cached).
    consistency_gamma: float = 3.0
    consistency_max_samples: int = 0   # 0 = one continuation per forget text
    consistency_dir: str = "data/elm_consistency"
    generate_consistency_if_missing: bool = True
    # Optional {concept: text} overrides for the expert / novice templates.
    concept_descriptions: Optional[Dict[str, str]] = None
    # Dtype of ELM's working model, which is also the frozen teacher (adapters
    # disabled) and what the LoRA is merged into, and of fluency-data sampling.
    # float32 = the released code's default (erase.py --dtype float32): eta
    # (100-1000) multiplies the expert-novice log-prob difference, so bf16
    # rounding in the teacher logits is amplified into the target, and small
    # LoRA updates can be rounded away when merged into bf16 weights.
    # "bfloat16" halves memory. The merged model is then cast to the pipeline
    # model's dtype (bf16) for evaluation, relearning and the saved checkpoint,
    # like every other method; the share of the update that survives the cast
    # is logged per cell.
    dtype: str = "float32"


@dataclass
class EvalConfig:
    alpaca: bool = False
    min_mmlu: float = 0.7
    max_qa_acc: float = 0.6
    alpaca_batch_size: Optional[int] = None
    skip_llm_judge: bool = False


@dataclass
class RelearningConfig:
    enabled: bool = True
    max_paragraphs: int = 100
    csv_path: str = "data/relearn_paragraphs.json"


@dataclass
class CheckpointConfig:
    """Optional export of the post-unlearning model weights."""
    enabled: bool = False
    root: str = "unlearned_checkpoints"


# ========================================================================== #
# Top-level RunConfig                                                         #
# ========================================================================== #

@dataclass
class RunConfig:
    """Top-level run configuration.

    Fields with defaults can be omitted from YAML. ``concepts`` and
    ``train_eval`` are always set from the CLI, not YAML.
    """
    method: str = "snmf"
    model_name: str = "google/gemma-2-2b-it"
    cache_dir: str = ""
    rank: int = 100
    seed: int = 42
    topk: int = 20
    overwrite: bool = False
    final_test_only: bool = False
    run_tests_after_train: bool = True
    features_source: str = "hf"  # "hf": download features from the HF dataset; "local": read mf_outputs/ as-is
    neutral_path: str = "data/neutral_sentences.json"
    # Empty keeps grid logs under results/. A relative path is resolved from the repo root.
    results_root: str = ""

    ember_step: EMBERStepConfig = field(default_factory=EMBERStepConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    relearning: RelearningConfig = field(default_factory=RelearningConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    snmf: SNMFGridConfig = field(default_factory=SNMFGridConfig)
    rmu: RMUGridConfig = field(default_factory=RMUGridConfig)
    crisp: CRISPGridConfig = field(default_factory=CRISPGridConfig)
    ember: EMBERConfig = field(default_factory=EMBERConfig)
    pisces: PISCESGridConfig = field(default_factory=PISCESGridConfig)
    elm: ELMGridConfig = field(default_factory=ELMGridConfig)

    # CLI-supplied (not from YAML):
    concepts: List[str] = field(default_factory=list)
    train_eval: str = "mc"

    # ------------------------------------------------------------------ #
    def validate(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"Unknown method {self.method!r}; expected one of {METHODS}")
        if self.train_eval not in TRAIN_EVAL_MODES:
            raise ValueError(f"Unknown train_eval {self.train_eval!r}; "
                             f"expected one of {TRAIN_EVAL_MODES}")
        if self.train_eval == "open" and self.eval.skip_llm_judge:
            raise ValueError(
                "train_eval='open' requires Gemini LLM judging for open-QA "
                "scoring; cannot combine with eval.skip_llm_judge=true "
                "(or --skip-llm-judge)."
            )
        _require_gemini_for_open_eval(self.train_eval)
        if not self.concepts:
            raise ValueError("RunConfig.concepts is empty (pass --concepts on CLI)")
        neutral = resolve_neutral_path(self.neutral_path)
        if not neutral.is_file():
            raise ValueError(f"neutral_path not found: {neutral}")
        if self.rank <= 0:
            raise ValueError(f"rank must be positive, got {self.rank}")
        if self.features_source not in ("hf", "local"):
            raise ValueError(f"features_source must be 'hf' or 'local', got "
                             f"{self.features_source!r}")
        if (self.selection.neurons_thresh is not None
                and self.selection.coverage_thresh is not None):
            raise ValueError("Use at most one of selection.neurons_thresh / coverage_thresh")
        if self.method == "ember" and self.ember_step.enabled:
            self.ember_step.enabled = False
        if self.method == "crisp":
            if self.crisp.lora_targets not in ("all", "mlp", "down"):
                raise ValueError(
                    "crisp.lora_targets must be 'all', 'mlp', or 'down', "
                    f"got {self.crisp.lora_targets!r}"
                )
            if self.crisp.truncate_len < 0:
                raise ValueError(
                    "crisp.truncate_len must be >= 0, "
                    f"got {self.crisp.truncate_len}"
                )
            if self.crisp.layer_ranges is not None:
                from ember.erasure.methods.crisp import validate_layer_ranges
                validate_layer_ranges(self.crisp.layer_ranges, self.model_name)
        if self.method == "rmu" and self.rmu.update_settings is not None:
            from ember.erasure.methods.rmu import validate_update_settings
            validate_update_settings(self.rmu.update_settings, self.model_name)
        if self.method == "elm":
            if self.ember_step.enabled:
                raise ValueError("ELM runs without the EMBER embedding step; "
                                 "set ember_step.enabled: false")
            if self.elm.eta_schedule not in ("linear", "constant"):
                raise ValueError("elm.eta_schedule must be 'linear' or 'constant', "
                                 f"got {self.elm.eta_schedule!r}")
            if self.elm.dtype not in ("float32", "bfloat16"):
                raise ValueError("elm.dtype must be 'float32' or 'bfloat16', "
                                 f"got {self.elm.dtype!r}")
            if self.elm.lora_targets not in ("all", "mlp", "attn"):
                raise ValueError("elm.lora_targets must be 'all', 'mlp' or 'attn', "
                                 f"got {self.elm.lora_targets!r}")
            if self.elm.layer_bands is not None:
                from ember.erasure.methods.elm import validate_layer_bands
                validate_layer_bands(self.elm.layer_bands, self.model_name)
        if self.method == "snmf":
            from ember.erasure.methods.snmf import validate_snmf_layer_ranges
            validate_snmf_layer_ranges(
                self.snmf.layer_ranges_in,
                self.snmf.layer_ranges_out,
                self.model_name,
            )


# ========================================================================== #
# YAML loader                                                                 #
# ========================================================================== #

def _instantiate(cls, raw: Any) -> Any:
    """Recursively build a dataclass tree from a dict."""
    if not is_dataclass(cls):
        return raw
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise TypeError(f"Expected a mapping for {cls.__name__}, got {type(raw).__name__}")

    known = {f.name: f for f in fields(cls)}
    unknown = set(raw) - set(known)
    if unknown:
        raise ValueError(f"Unknown keys in {cls.__name__}: {sorted(unknown)}")

    kwargs: Dict[str, Any] = {}
    for name, f in known.items():
        if name not in raw:
            continue
        kwargs[name] = _instantiate(f.type if is_dataclass(f.type) else f.type, raw[name])
    return cls(**kwargs)


def load_yaml(path: Path) -> RunConfig:
    """Parse a YAML file into a :class:`RunConfig`."""
    raw = yaml.safe_load(Path(path).read_text())
    if raw is None:
        raw = {}

    sub_classes = {
        "ember_step": EMBERStepConfig,
        "selection": SelectionConfig,
        "eval": EvalConfig,
        "relearning": RelearningConfig,
        "checkpoint": CheckpointConfig,
        "snmf": SNMFGridConfig,
        "rmu": RMUGridConfig,
        "crisp": CRISPGridConfig,
        "ember": EMBERConfig,
        "pisces": PISCESGridConfig,
        "elm": ELMGridConfig,
    }

    known = {f.name for f in fields(RunConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown keys in RunConfig: {sorted(unknown)}")

    kwargs: Dict[str, Any] = {}
    for k, v in raw.items():
        if k in sub_classes:
            kwargs[k] = _instantiate(sub_classes[k], v)
        else:
            kwargs[k] = v
    return RunConfig(**kwargs)


# ========================================================================== #
# CLI                                                                         #
# ========================================================================== #

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ember",
        description="Run the EMBER erasure pipeline from a YAML config.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", required=True, type=Path,
                   help="Path to a YAML config (see configs/).")
    p.add_argument("--concepts", nargs="+", required=True,
                   help="One or more concept names.")
    p.add_argument("--train-eval", choices=TRAIN_EVAL_MODES, default="mc",
                   help="Which question format drives the grid search.")
    p.add_argument("--seed", type=int, default=None,
                   help="Override the config's seed.")
    p.add_argument("--overwrite", action="store_true", default=False,
                   help="Re-run cells already present in the HP CSV.")
    p.add_argument("--final-test-only", action="store_true", default=False,
                   help="Skip grid and validate; re-pick best HP and run final test.")
    p.add_argument("--rank", type=int, default=None,
                   help="Override the config's rank.")
    p.add_argument("--features-source", choices=["hf", "local"], default=None,
                   help="Where to get features: 'hf' downloads them from the "
                        "ClSu/ember-features dataset, 'local' reads mf_outputs/ as-is.")
    p.add_argument("--skip-llm-judge", action="store_true", default=False,
                   help="Skip Gemini calls for Alpaca and open-QA baselines/eval.")
    p.add_argument("--checkpoint-root", type=str, default=None,
                   help="Override checkpoint.root from the YAML config.")
    p.add_argument("--neutral-path", type=str, default=None,
                   help="Retain corpus JSON (default: data/neutral_sentences.json).")
    return p


def parse_args(argv: Optional[List[str]] = None) -> RunConfig:
    """Parse CLI args, merge with YAML config, and return a validated RunConfig."""
    args = build_parser().parse_args(argv)
    cfg = load_yaml(args.config)
    cfg.concepts = list(args.concepts)
    cfg.train_eval = args.train_eval
    if args.seed is not None:
        cfg.seed = args.seed
    if args.overwrite:
        cfg.overwrite = True
    if args.final_test_only:
        cfg.final_test_only = True
    if args.rank is not None:
        cfg.rank = args.rank
    if args.features_source is not None:
        cfg.features_source = args.features_source
    if args.skip_llm_judge:
        cfg.eval.skip_llm_judge = True
    if args.checkpoint_root is not None:
        cfg.checkpoint.root = args.checkpoint_root
    if args.neutral_path is not None:
        cfg.neutral_path = args.neutral_path
    cfg.validate()
    return cfg


__all__ = [
    "METHODS", "TRAIN_EVAL_MODES",
    "EMBERStepConfig", "SelectionConfig",
    "SNMFGridConfig", "RMUGridConfig", "CRISPGridConfig", "EMBERConfig",
    "PISCESGridConfig", "ELMGridConfig",
    "EvalConfig", "RelearningConfig", "CheckpointConfig", "RunConfig",
    "load_yaml", "build_parser", "parse_args",
]
