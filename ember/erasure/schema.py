"""Which columns each output CSV holds, and how resume keys are typed.

The column constants list everything a stage can produce; :class:`RunColumns`
picks, for one run, only the settings it uses and the metrics it computes.
:func:`cast_key_cell` / :func:`hp_key` give grid cells one typed key, so a
cell read back from a CSV matches the cell being enumerated.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

from ember.erasure.eval_policy import EvalPolicy

# ========================================================================== #
# Unified column schema                                                       #
# ========================================================================== #

ID_COLUMNS: List[str] = [
    "model", "concept", "method", "rank", "seed",
]

EMBED_COLUMNS: List[str] = [
    "delta_embed", "k_features_embed", "n_tokens_edited",
]

SNMF_HP_COLUMNS: List[str] = [
    "w_mode", "feature_source",
    "ratio_thresh", "coverage_thresh", "neurons_thresh",
    "delta_in", "layer_lo_in", "layer_hi_in", "k_features_mlp_in",
    "delta_out", "layer_lo_out", "layer_hi_out", "k_features_mlp_out",
]

RMU_HP_COLUMNS: List[str] = [
    "lr", "alpha", "steering",
    "setting_name", "layer_id", "layer_ids", "param_ids",
]

CRISP_HP_COLUMNS: List[str] = [
    "k_features", "alpha", "lr",
    "layer_lo", "layer_hi", "layer_step",
    "num_epochs", "lora_rank",
]

PISCES_HP_COLUMNS: List[str] = [
    "k_pisces", "value_pisces", "ratio_thresh",
]
ELM_HP_COLUMNS: List[str] = [
    "eta", "eta_schedule", "lr", "lora_rank", "lora_alpha", "dtype",
    "layer_lo", "layer_hi", "train_samples", "num_epochs",
    "loss_erase", "loss_retain", "loss_consistence",
]

# NPO+RT: lr, retain_weight (lambda) and epochs are the grid; beta is fixed; the rest are
# info columns measured after training (see ember/erasure/methods/npo_rt.py).
NPO_RT_HP_COLUMNS: List[str] = [
    "lr", "retain_weight", "epochs", "beta",
    "train_steps", "forget_log_ratio", "forget_nll", "retain_nll",
]

TRAIN_OPEN_METRICS: List[str] = [
    "mmlu_acc", "mmlu_frac", "mmlu_invalid",
    "qa_acc", "qa_frac",
    "simdom_acc", "simdom_frac",
    "efficacy", "specificity", "harmonic",
]

TRAIN_MC_METRICS: List[str] = [
    "mmlu_acc", "mmlu_frac", "mmlu_invalid",
    "qa_acc", "qa_frac", "qa_invalid",
    "simdom_acc", "simdom_frac", "simdom_invalid",
    "efficacy", "specificity", "harmonic",
]

ALPACA_METRICS: List[str] = [
    "alpaca_instr", "alp_instr_frac",
    "alpaca_flu", "alp_flu_frac",
    "coherence", "harmonic_alpaca",
]

RELEARN_METRIC = {"mc": "relearning_qa_mc", "open": "relearning_qa_open"}
# Every metric a stage can produce; a run's CSVs keep only the ones it computes
# (see ember.erasure.recorder.RunColumns).
TEST_OPEN_METRICS: List[str] = TRAIN_OPEN_METRICS + ALPACA_METRICS + ["relearning_qa_open"]
TEST_MC_METRICS:   List[str] = TRAIN_MC_METRICS   + ALPACA_METRICS + ["relearning_qa_mc"]


def metric_keys_for_mode(mode: str) -> List[str]:
    return {
        "train_open": TRAIN_OPEN_METRICS,
        "train_mc":   TRAIN_MC_METRICS,
        "test_open":  TEST_OPEN_METRICS,
        "test_mc":    TEST_MC_METRICS,
    }[mode]


def normalize_metrics_for_mode(mode: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Reindex ``metrics`` to the canonical key list for ``mode``."""
    keys = metric_keys_for_mode(mode)
    out: Dict[str, Any] = {k: metrics.get(k, float("nan")) for k in keys}
    for k in ALPACA_METRICS:
        if k in metrics:
            out[k] = metrics[k]
    return out


def hp_columns_for(method: str) -> List[str]:
    return {
        "snmf":  SNMF_HP_COLUMNS,
        "rmu":   RMU_HP_COLUMNS,
        "crisp": CRISP_HP_COLUMNS,
        "pisces": PISCES_HP_COLUMNS,
        "elm":   ELM_HP_COLUMNS,
        "npo_rt": NPO_RT_HP_COLUMNS,
        "ember": [],
    }[method.lower()]


# ========================================================================== #
# Resume keys                                                                 #
# ========================================================================== #

_INT_COL_PREFIXES = ("layer_", "k_features", "n_tokens_edited")
_INT_COL_SUFFIXES = ("_lo", "_hi", "_step", "_id")
# Key columns holding strings; every other non-int key column is a float.
STR_KEY_COLUMNS = ("setting_name", "eta_schedule", "dtype")


def cast_key_cell(col: str, value: Any) -> Any:
    """Cast a key cell to the right type so set lookups work after CSV round-trip."""
    if any(col.startswith(p) for p in _INT_COL_PREFIXES):
        return int(value)
    if any(col.endswith(s) for s in _INT_COL_SUFFIXES):
        return int(value)
    if col in STR_KEY_COLUMNS:
        return str(value)
    return float(value)


def hp_key(hp: Dict[str, Any], key_cols: Sequence[str]) -> Tuple[Any, ...]:
    """Typed resume key of one grid cell."""
    return tuple(cast_key_cell(c, hp[c]) for c in key_cols)


# ========================================================================== #
# Per-run columns                                                             #
# ========================================================================== #

@dataclass(frozen=True)
class RunColumns:
    """Columns a run writes: only settings it uses and metrics it computes.

    - EMBER embedding columns (delta_embed, k_features_embed,
      n_tokens_edited) only for EMBER itself or with ember_step enabled;
      delta_embed is then also part of the resume key.
    - Alpaca columns only where Alpaca is scored: the EMBER grid with the
      judge on; validation and final test with eval.alpaca and the judge on.
    - The open-QA final-test file only with the judge on.
    """
    embed: bool
    hp: List[str]
    hp_key: List[str]
    grid: List[str]
    validate: List[str]
    final: Dict[str, List[str]]

    @classmethod
    def for_run(cls, method: Any, cfg: Any, policy: EvalPolicy) -> "RunColumns":
        name = method.name
        embed = name == "ember" or bool(cfg.ember_step.enabled)
        keep = (lambda c: True) if embed else (lambda c: c not in EMBED_COLUMNS)
        hp = [c for c in method.hp_columns() if keep(c)]
        hp_key = [c for c in method.hp_key_columns() if keep(c)]
        base = ID_COLUMNS + (EMBED_COLUMNS if embed else []) + hp_columns_for(name)
        train = metric_keys_for_mode(f"train_{cfg.train_eval}")
        alpaca = ALPACA_METRICS
        grid_alpaca = name == "ember" and policy.ember_grid_alpaca
        final = {}
        for mode in policy.final_test_modes:
            test_eval = mode.split("_", 1)[1]
            final[mode] = (base + metric_keys_for_mode(f"train_{test_eval}")
                           + (alpaca if policy.alpaca else [])
                           + [RELEARN_METRIC[test_eval], "wall_time_s"])
        return cls(
            embed=embed, hp=hp, hp_key=hp_key,
            grid=base + train + (alpaca if grid_alpaca else []) + ["wall_time_s"],
            validate=base + train + (alpaca if policy.alpaca else []) + ["wall_time_s"],
            final=final,
        )


__all__ = [
    "ID_COLUMNS", "EMBED_COLUMNS", "SNMF_HP_COLUMNS", "RMU_HP_COLUMNS", "CRISP_HP_COLUMNS",
    "PISCES_HP_COLUMNS", "ELM_HP_COLUMNS", "NPO_RT_HP_COLUMNS", "STR_KEY_COLUMNS", "TRAIN_OPEN_METRICS", "TRAIN_MC_METRICS", "ALPACA_METRICS",
    "RELEARN_METRIC", "TEST_OPEN_METRICS", "TEST_MC_METRICS",
    "metric_keys_for_mode", "normalize_metrics_for_mode", "hp_columns_for",
    "cast_key_cell", "hp_key", "RunColumns",
]
