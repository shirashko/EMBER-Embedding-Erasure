"""Run configuration: YAML loading, the shared sections, and the CLI.

A run is specified by:

    1. A YAML file in ``configs/`` holding everything invariant for a
       (method, model) combination: grid values, feature-selection
       thresholds, eval settings. A YAML file may start from other files
       with ``extends:`` (see :func:`load_raw`).

    2. A small CLI for the per-invocation choices that vary across runs:
       ``--concepts``, ``--train-eval``, ``--seed``, ``--overwrite``.

The shared sections (``ember_step``, ``feature_selection``, ``hp_selection``,
``eval``, ``relearning``, ``checkpoint``) are defined here. Each method owns
its own section: the dataclass is ``Method.config_class`` in
``ember/erasure/methods/<method>.py``, the YAML key is the method name, and
only the section of the configured method is accepted. It is available as
``RunConfig.method_cfg``.

Loading is strict: unknown keys are errors, with a "did you mean" hint.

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
import difflib
import os
import typing
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

METHODS = ("snmf", "rmu", "crisp", "ember", "pisces")
TRAIN_EVAL_MODES = ("mc", "open")

EMBER_DELTAS = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0, 200.0, 500.0, 1000.0]


class ConfigError(ValueError):
    """A config file has unknown keys, a bad ``extends:`` chain, or bad values."""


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
# Shared sections                                                             #
# ========================================================================== #

@dataclass
class EMBERStepConfig:
    """Pre-step EMBER grid (run before the main method grid).

    Skipped when ``method == "ember"`` (EMBER is the method, not a pre-step).
    For other methods, when ``enabled=True`` a cached best-embed CSV from a
    prior ember-only run is reused if present; otherwise the EMBER grid runs
    here over ``deltas``.
    """
    enabled: bool = False
    deltas: List[float] = field(default_factory=lambda: list(EMBER_DELTAS))


@dataclass
class FeatureSelectionConfig:
    """Thresholds for picking concept features (SNMF edits, EMBER embedding edits)."""
    ratio_thresh: Optional[float] = None
    coverage_thresh: Optional[float] = None
    neurons_thresh: Optional[int] = None


@dataclass
class HPSelectionConfig:
    """How the best hyper-parameter cell is chosen (ember.erasure.selection)."""
    # A grid / validation cell whose evaluation had more than this fraction of
    # unparseable answers (qa_invalid or mmlu_invalid) is not eligible at grid
    # top-k, validation or the final-test pick. Unparseable answers count as
    # wrong, so such cells look like strong forgetting while generation is
    # broken. Provisional default.
    max_invalid_rate: float = 0.2


@dataclass
class EvalConfig:
    alpaca: bool = False
    min_mmlu: float = 0.7
    max_qa_acc: float = 0.6
    alpaca_batch_size: Optional[int] = None
    skip_llm_judge: bool = False
    # Write the raw multiple-choice generations of the final test and of the
    # post-relearning eval (generations_*.jsonl) next to the final-test CSVs.
    save_generations: bool = True


@dataclass
class RelearningConfig:
    enabled: bool = True
    max_paragraphs: int = 100
    csv_path: str = "data/relearn_paragraphs.json"


@dataclass
class CheckpointConfig:
    """Optional export of the post-unlearning model weights (under ``output_root``)."""
    enabled: bool = False


SHARED_SECTIONS: Dict[str, type] = {
    "ember_step": EMBERStepConfig,
    "feature_selection": FeatureSelectionConfig,
    "hp_selection": HPSelectionConfig,
    "eval": EvalConfig,
    "relearning": RelearningConfig,
    "checkpoint": CheckpointConfig,
}


# ========================================================================== #
# Top-level RunConfig                                                         #
# ========================================================================== #

@dataclass
class RunConfig:
    """Top-level run configuration.

    Fields with defaults can be omitted from YAML. ``concepts`` and
    ``train_eval`` are always set from the CLI, not YAML.
    """
    method: str = ""
    model_name: str = "google/gemma-2-2b-it"
    cache_dir: str = ""
    rank: int = 100
    seed: int = 42
    topk: int = 20
    overwrite: bool = False
    final_test_only: bool = False
    run_tests_after_train: bool = True
    features_source: str = "hf"  # "hf": download features from the HF dataset; "local": read mf_outputs/ as-is
    # Everything a run writes goes under this folder: results/ (grid, validation,
    # final-test CSVs) and checkpoints/. Relative paths are resolved from the repo root.
    output_root: str = "outputs"

    ember_step: EMBERStepConfig = field(default_factory=EMBERStepConfig)
    feature_selection: FeatureSelectionConfig = field(default_factory=FeatureSelectionConfig)
    hp_selection: HPSelectionConfig = field(default_factory=HPSelectionConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    relearning: RelearningConfig = field(default_factory=RelearningConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    # The configured method's own section (``Method.config_class``).
    method_cfg: Any = None

    # CLI-supplied (not from YAML):
    concepts: List[str] = field(default_factory=list)
    train_eval: str = "mc"

    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        """Plain dict, with the method section under the method's name (as in YAML)."""
        out = asdict(self)
        section = out.pop("method_cfg")
        out[self.method] = section
        return out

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
        if self.train_eval == "open":
            from ember.local_datasets import open_qa_concepts
            missing = [c for c in self.concepts if c not in open_qa_concepts()]
            if missing:
                raise ValueError(
                    f"train_eval='open' needs open-ended questions, but data/open_questions.json "
                    f"has none for {missing}; use --train-eval mc for these concepts.")
        if self.rank <= 0:
            raise ValueError(f"rank must be positive, got {self.rank}")
        if self.features_source not in ("hf", "local"):
            raise ValueError(f"features_source must be 'hf' or 'local', got "
                             f"{self.features_source!r}")
        if (self.feature_selection.neurons_thresh is not None
                and self.feature_selection.coverage_thresh is not None):
            raise ValueError("Use at most one of feature_selection.neurons_thresh / "
                             "coverage_thresh")
        if not 0.0 <= float(self.hp_selection.max_invalid_rate) <= 1.0:
            raise ValueError("hp_selection.max_invalid_rate must be in [0, 1], "
                             f"got {self.hp_selection.max_invalid_rate}")
        if self.method == "ember" and self.ember_step.enabled:
            self.ember_step.enabled = False
        _method(self.method).validate_config(self)


def _method(name: str) -> Any:
    # Imported lazily: method modules import this module.
    from ember.erasure.methods.base import get
    return get(name)


# ========================================================================== #
# YAML loading                                                                #
# ========================================================================== #

def _deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    """``over`` on top of ``base``; nested mappings merge, everything else replaces."""
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_raw(path: Path, _chain: Optional[List[Path]] = None) -> Dict[str, Any]:
    """Read a YAML config and resolve its ``extends:`` chain into one mapping.

    ``extends:`` names one file or a list of files, relative to the file that
    names them. Parents are merged in order, then the file itself on top:
    nested mappings merge key by key, lists and scalars replace.
    """
    path = Path(path).resolve()
    chain = list(_chain or [])
    if path in chain:
        cycle = " -> ".join(str(p) for p in chain + [path])
        raise ConfigError(f"extends: cycle: {cycle}")
    if not path.is_file():
        where = f" (extended by {chain[-1]})" if chain else ""
        raise ConfigError(f"config file not found: {path}{where}")
    raw = yaml.safe_load(path.read_text())
    raw = {} if raw is None else raw
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    parents = raw.pop("extends", None) or []
    if isinstance(parents, str):
        parents = [parents]
    merged: Dict[str, Any] = {}
    for parent in parents:
        merged = _deep_merge(merged, load_raw(path.parent / parent, chain + [path]))
    return _deep_merge(merged, raw)


def _hint(key: str, choices: List[str]) -> str:
    close = difflib.get_close_matches(key, choices, n=1, cutoff=0.6)
    return f" (did you mean {close[0]!r}?)" if close else ""


def _field_type(cls: type, name: str) -> Any:
    return typing.get_type_hints(cls)[name]


def _build(cls: type, raw: Any, where: str, errors: List[str]) -> Any:
    """Build dataclass ``cls`` from ``raw``; unknown keys are added to ``errors``."""
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        errors.append(f"{where}: expected a mapping, got {type(raw).__name__}")
        return cls()
    known = [f.name for f in fields(cls)]
    for k in raw:
        if k not in known:
            errors.append(f"{where}: unknown key {k!r}{_hint(k, known)}")
    kwargs: Dict[str, Any] = {}
    for name in known:
        if name not in raw:
            continue
        ftype = _field_type(cls, name)
        if is_dataclass(ftype):
            kwargs[name] = _build(ftype, raw[name], f"{where}.{name}", errors)
        else:
            kwargs[name] = raw[name]
    return cls(**kwargs)


_YAML_TOP_KEYS = [f.name for f in fields(RunConfig)
                  if f.name not in ("method_cfg", "concepts", "train_eval")]


def config_from_dict(raw: Dict[str, Any], source: str = "<config>") -> RunConfig:
    """Build a :class:`RunConfig` from a resolved mapping, strictly."""
    errors: List[str] = []
    method = raw.get("method")
    if method not in METHODS:
        raise ConfigError(f"{source}: 'method' must be one of {METHODS}, got {method!r}")
    kwargs: Dict[str, Any] = {}
    for k, v in raw.items():
        if k == method:
            continue
        if k in METHODS:
            errors.append(f"{source}: section {k!r} is for method {k!r}, "
                          f"but this config runs method {method!r}")
        elif k in SHARED_SECTIONS:
            kwargs[k] = _build(SHARED_SECTIONS[k], v, f"{source}: {k}", errors)
        elif k in _YAML_TOP_KEYS:
            kwargs[k] = v
        else:
            errors.append(f"{source}: unknown key {k!r}"
                          f"{_hint(k, _YAML_TOP_KEYS + list(SHARED_SECTIONS) + [method])}")
    section_cls = _method(method).config_class
    kwargs["method_cfg"] = _build(section_cls, raw.get(method), f"{source}: {method}", errors)
    if errors:
        raise ConfigError("invalid config:\n  " + "\n  ".join(errors))
    return RunConfig(**kwargs)


def load_yaml(path: Path) -> RunConfig:
    """Parse a YAML file (and its ``extends:`` chain) into a :class:`RunConfig`."""
    return config_from_dict(load_raw(path), source=str(path))


# ========================================================================== #
# CLI                                                                         #
# ========================================================================== #

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ember",
        description="Run the EMBER erasure pipeline from a YAML config.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", type=Path,
                     help="Path to a YAML config (see configs/).")
    src.add_argument("--reproduce", metavar="METHOD/MODEL",
                     help="Rerun the selected cell for --concepts from "
                          "configs/reproduce/selected_hyperparameters.yaml (e.g. snmf/gemma).")
    p.add_argument("--concepts", nargs="+", required=True,
                   help="One or more concept names (exactly one with --reproduce).")
    p.add_argument("--train-eval", choices=TRAIN_EVAL_MODES, default=None,
                   help="Which question format drives the grid search "
                        "(default: mc; with --reproduce, the method's paper setting).")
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
    p.add_argument("--output-root", type=str, default=None,
                   help="Override output_root from the YAML config.")
    return p


def parse_args(argv: Optional[List[str]] = None) -> RunConfig:
    """Parse CLI args, merge with YAML config, and return a validated RunConfig."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.reproduce:
        from ember import reproduce
        if len(args.concepts) != 1:
            parser.error("--reproduce takes exactly one concept")
        cfg = reproduce.resolve(args.reproduce, args.concepts[0])
        default_eval = reproduce.TRAIN_EVAL[cfg.method]
    else:
        cfg = load_yaml(args.config)
        default_eval = "mc"
    cfg.concepts = list(args.concepts)
    cfg.train_eval = args.train_eval or default_eval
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
    if args.output_root is not None:
        cfg.output_root = args.output_root
    cfg.validate()
    return cfg


__all__ = [
    "METHODS", "TRAIN_EVAL_MODES", "EMBER_DELTAS", "ConfigError", "SHARED_SECTIONS",
    "EMBERStepConfig", "FeatureSelectionConfig", "HPSelectionConfig",
    "EvalConfig", "RelearningConfig", "CheckpointConfig", "RunConfig",
    "load_raw", "config_from_dict", "load_yaml", "build_parser", "parse_args",
]
