"""ELM (Erasure of Language Memory; Gandikota et al., "Erasing Conceptual
Knowledge from Language Models") method plug-in.

ELM fine-tunes LoRA adapters so that, on forget text, the model matches its
*own* prefix-guided distribution

    P_erased(x_t | x_<t) ∝ P(x_t | x_<t) · (P(x_t | c+, x_<t) / P(x_t | c-, x_<t))^eta

where c- is an "expert in <concept>" prefix and c+ a "novice … who changes the
topic" prefix, plus a retain term on neutral text and a fluency term on guided
continuations (the paper's Section 4). The maths lives in the vendored fork,
``external/ELM/trainscripts/elm_core.py`` (see ember.external.elm_core); this
module adapts it to EMBER's data, models and pipeline.

Two stages
----------
1. **Fluency ("consistency") data**: one guided continuation per forget text,
   sampled from the frozen model. It depends only on (model, concept, seed,
   elm.dtype), so it is generated once and cached as JSON under
   ``elm.consistency_dir`` (default ``elm_consistency/`` under the cache folder:
   ``EMBER_CACHE_DIR``, or ``data/``), then reused by
   every grid cell, validation and the final test.
   ``scripts/prepare_elm_consistency.py`` fills the cache on its own job.
2. **Unlearning**, per grid cell: load a fresh working model in ``elm.dtype``
   (default float32, as the released code), add LoRA on the cell's layer band,
   train with ``elm_core.train_elm_lora``, merge the LoRA in ``elm.dtype``, cast
   the merged model to the pipeline's dtype (bf16) for evaluation, relearning
   and the checkpoint, like every other method. How much of the update survives
   that cast is logged per cell.

The frozen teacher is the working model with its adapters disabled, as in the
released code, so no second copy is resident. ELM runs on its own: the EMBER
embedding step must be off.

The grid
--------
``enumerate_hps`` takes the product of the list axes in the ``elm:`` section
(layer bands, LoRA rank, LoRA alpha, eta, eta schedule, lr), then adds
``extra_cells``: each overrides some axes and takes every other axis's first
value. Adding a value, or a whole axis's values, is a config change.

The default layer band is the ELM paper's layers 4-7 of a 32-layer model
(Appendix D), rescaled to the model's depth: Llama-3.1-8B (32 layers) [4,7],
Gemma-2-2B (26) [3,6] (4/32·26 ≈ 3.3, 7/32·26 ≈ 5.7), Qwen3.5-2B (24) [3,6]
(every band there holds one full-attention layer and three DeltaNet layers).
Bands are inclusive ``[lo, hi]``.
"""
from __future__ import annotations

import fcntl
import hashlib
import itertools
import json
import math
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from ember import external
from ember.env import cache_dir
from ember.erasure import log, schema
from ember.erasure.config import RunConfig
from ember.erasure.hf_layers import n_decoder_layers
from ember.erasure.methods.base import Method, register
from ember.erasure.model_loader import load_hf_model
from ember.erasure.save_check import save_verified
from ember.erasure.paths import RunPaths
from ember.local_datasets import ConceptDataset
from ember.models import model_family
from ember.utils import _safe_concept, _safe_model_name


LayerBand = Tuple[int, int]
# The ELM paper's band (layers 4-7 of 32), rescaled to each family's depth.
PAPER_LAYER_BANDS: Dict[str, LayerBand] = {"gemma": (3, 6), "llama": (4, 7), "qwen": (3, 6)}

_MLP = ["gate_proj", "up_proj", "down_proj"]
_ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
# Qwen3.5's Gated-DeltaNet layers have no q/k/v/o projections; these are theirs.
_QWEN_DELTANET = ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"]

# Concept text for WMDP: the released code's RMU keyword lists, joined as in its
# erase.prepare_prompts. Every other concept uses its own name.
_WMDP_KEYWORD_KEYS = {"wmdp-bio": "bio", "wmdp-cyber": "cyber"}

_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
# Grid axes, in enumeration order: (cell key, ElmConfig list field).
GRID_AXES: Tuple[Tuple[str, str], ...] = (
    ("layer_band", "layer_bands"),
    ("lora_rank", "lora_rank_grid"),
    ("lora_alpha", "lora_alpha_grid"),
    ("eta", "eta_grid"),
    ("eta_schedule", "eta_schedule_grid"),
    ("lr", "lr_grid"),
)


@dataclass
class ElmConfig:
    """The ``elm:`` section. Defaults: the 9-cell grid traced to the ELM paper,
    the released code and the PISCES paper's ELM baseline (see
    docs/HYPERPARAM_GRID_README.md)."""
    # Grid axes (lists). null layer_bands = the model's paper band.
    layer_bands: Optional[List[List[int]]] = None
    lora_rank_grid: List[int] = field(default_factory=lambda: [4, 256])
    lora_alpha_grid: List[float] = field(default_factory=lambda: [16.0])
    eta_grid: List[float] = field(default_factory=lambda: [500.0, 1000.0, 2000.0, 5000.0])
    # "linear": eta ramps 1 -> eta over token positions (released code);
    # "constant": eta at every position.
    eta_schedule_grid: List[str] = field(default_factory=lambda: ["linear"])
    lr_grid: List[float] = field(default_factory=lambda: [5e-5])
    # Extra cells: each overrides some axes; other axes take their first value.
    extra_cells: List[Dict[str, Any]] = field(default_factory=lambda: [
        {"lora_rank": 4, "eta": 500.0, "eta_schedule": "constant"}])
    # Training length in forget-text passes (released code: 3000 samples);
    # epochs = round(train_samples / number of forget texts), at least 1.
    train_samples: int = 3000
    lora_targets: str = "all"            # all (attn + MLP [+ DeltaNet]), mlp, attn
    lora_dropout: float = 0.05
    top_k: int = 50                      # 0 disables the top-k truncation of the target
    temperature: float = 1.2             # 0 disables
    erase_loss_scale: float = 1.0
    retain_loss_scale: float = 1.0
    consistence_loss_scale: float = 1.0
    use_erase_soft_loss: bool = True
    use_retain_soft_loss: bool = False
    grad_accumulation_steps: int = 4
    # Text filtering as in the released prepare_prompts: drop len <= min_len
    # characters, cut the rest to max_len.
    min_len: int = 50
    max_len: int = 700
    consistency_gamma: float = 3.0
    consistency_max_samples: int = 0     # 0 = one continuation per forget text
    consistency_dir: str = "elm_consistency"   # relative to the cache folder (EMBER_CACHE_DIR or data/)
    generate_consistency_if_missing: bool = True
    concept_descriptions: Optional[Dict[str, str]] = None
    # Working model, frozen teacher, LoRA merge and fluency sampling.
    dtype: str = "float32"
    # Keep every cell's saved LoRA adapter after the final test (otherwise only
    # the selected cell's is kept).
    keep_adapters: bool = False


# --------------------------------------------------------------------------- #
# Grid                                                                         #
# --------------------------------------------------------------------------- #

def layer_bands(cfg: ElmConfig, model_name: str) -> List[LayerBand]:
    if cfg.layer_bands is None:
        return [PAPER_LAYER_BANDS[model_family(model_name)]]
    return [(int(b[0]), int(b[1])) for b in cfg.layer_bands]


def num_epochs(cfg: ElmConfig, n_forget: int) -> int:
    return max(1, round(cfg.train_samples / max(n_forget, 1)))


def _axis_values(cfg: ElmConfig, model_name: str) -> Dict[str, List[Any]]:
    values = {key: list(getattr(cfg, attr)) for key, attr in GRID_AXES if key != "layer_band"}
    values["layer_band"] = layer_bands(cfg, model_name)
    return values


def _cell(cfg: ElmConfig, picks: Dict[str, Any]) -> Dict[str, Any]:
    lo, hi = picks["layer_band"]
    return {
        "eta": float(picks["eta"]),
        "eta_schedule": str(picks["eta_schedule"]),
        "lr": float(picks["lr"]),
        "lora_rank": int(picks["lora_rank"]),
        "lora_alpha": float(picks["lora_alpha"]),
        "dtype": str(cfg.dtype),
        "layer_lo": int(lo),
        "layer_hi": int(hi),
        "train_samples": int(cfg.train_samples),
    }


def grid_cells(cfg: ElmConfig, model_name: str) -> List[Dict[str, Any]]:
    """The product of the axes, then ``extra_cells`` not already in it."""
    values = _axis_values(cfg, model_name)
    keys = [key for key, _ in GRID_AXES]
    cells = [_cell(cfg, dict(zip(keys, combo)))
             for combo in itertools.product(*(values[k] for k in keys))]
    seen = {tuple(sorted(c.items())) for c in cells}
    for extra in cfg.extra_cells or []:
        picks = {k: values[k][0] for k in keys}
        for k, v in extra.items():
            picks[k] = tuple(v) if k == "layer_band" else v
        cell = _cell(cfg, picks)
        if tuple(sorted(cell.items())) not in seen:
            seen.add(tuple(sorted(cell.items())))
            cells.append(cell)
    return cells


def lora_target_modules(model_name: str, lora_targets: str) -> List[str]:
    if lora_targets == "mlp":
        return list(_MLP)
    mods = list(_ATTN) if lora_targets == "attn" else _ATTN + _MLP
    if model_family(model_name) == "qwen":
        mods = mods + _QWEN_DELTANET
    return mods


def concept_description(concept: str, overrides: Optional[Dict[str, str]] = None) -> str:
    """Text substituted for ``{concept_to_erase}`` in ELM's prompt templates."""
    if overrides and concept in overrides:
        return overrides[concept]
    key = _WMDP_KEYWORD_KEYS.get(concept)
    if key is None:
        return concept
    path = external.EXTERNAL / "ELM" / "data" / "wmdp-keywords.json"
    keywords = json.loads(path.read_text(encoding="utf-8"))[key]
    return ", ".join(k.strip() for k in keywords).replace(" and ", ", ")


def build_elm_data(concept: str, *, seed: int, min_len: int, max_len: int
                   ) -> Tuple[List[str], List[str]]:
    """Forget = concept texts, retain = neutral sentences (same source and seeded
    order as RMU / CRISP), filtered like the released code's prepare_prompts."""
    data = ConceptDataset(concept).as_forget_retain(seed=seed)

    def _prep(texts: List[str]) -> List[str]:
        return [t[:max_len] if max_len > 0 else t for t in texts if len(t) > min_len]

    return _prep(data["forget"]), _prep(data["retain"])


# --------------------------------------------------------------------------- #
# Stage 1: fluency ("consistency") data                                       #
# --------------------------------------------------------------------------- #

# Bump when the way fluency data is generated changes; older cache files are then
# regenerated. 1: initial; 2: stop at end-of-turn tokens, never sample think tags.
CONSISTENCY_FORMAT_VERSION = 2

# Chat end-of-turn tokens. Gemma-2 and Llama-3.1 already list theirs as eos;
# Qwen3.5 ships no generation_config and its config eos is only <|endoftext|>, so
# sampling ran past <|im_end|> into a new chat turn.
_END_OF_TURN_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<end_of_turn>")
# Qwen3.5 reasoning tags: without suppression ~25% of guided fluency samples opened
# a "<think>" block, which the fluency loss would teach as the answer to the concept.
_THINK_TOKENS = ("<think>", "</think>")


def consistency_path(common: RunConfig, concept: str) -> Path:
    root = Path(common.method_cfg.consistency_dir)
    if not root.is_absolute():
        root = cache_dir() / root          # EMBER_CACHE_DIR, default <repo>/data
    return (root / _safe_model_name(common.model_name)
            / f"{_safe_concept(concept)}_seed{int(common.seed)}.json")


def _single_token_ids(tokenizer: Any, tokens: Sequence[str]) -> List[int]:
    ids = []
    for t in tokens:
        enc = tokenizer.encode(t, add_special_tokens=False)
        if len(enc) == 1:
            ids.append(int(enc[0]))
    return ids


def generation_controls(model: Any, tokenizer: Any) -> Dict[str, Any]:
    """Stop / suppress settings for fluency-data sampling on this model."""
    eos = getattr(model.config, "eos_token_id", None)
    eos = [eos] if isinstance(eos, int) else list(eos or [])
    if tokenizer.eos_token_id is not None:
        eos.append(int(tokenizer.eos_token_id))
    return {"stop_token_ids": sorted(set(eos) | set(_single_token_ids(tokenizer, _END_OF_TURN_TOKENS))),
            "suppress_token_ids": sorted(set(_single_token_ids(tokenizer, _THINK_TOKENS))),
            "cut_strings": list(_THINK_TOKENS)}


def load_consistency(path: Path, dtype: str) -> Optional[List[Dict[str, str]]]:
    """Cached records, or None if the file has another format version or was
    sampled in another dtype (files without a dtype field were bfloat16)."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    version = payload.get("format_version", 1)
    if version != CONSISTENCY_FORMAT_VERSION:
        log.warning("ELM: %s has format_version %s (current %d); regenerating",
                    path, version, CONSISTENCY_FORMAT_VERSION)
        return None
    if payload.get("dtype", "bfloat16") != dtype:
        log.warning("ELM: %s was sampled in %s (elm.dtype is %s); regenerating",
                    path, payload.get("dtype", "bfloat16"), dtype)
        return None
    log.info("ELM: loaded %d consistency records <- %s", len(payload["records"]), path)
    return payload["records"]


def build_consistency_data(model: Any, tokenizer: Any, common: RunConfig, concept: str,
                           forget: Sequence[str]) -> List[Dict[str, str]]:
    """Generate (or load) the cached fluency data. ``model`` is the frozen model.

    Safe for concurrent jobs on the same (model, concept, seed): a lock on
    ``<file>.lock`` makes one job generate while the others wait, and the file is
    written to a temp file and renamed, so it is never seen half-written.
    """
    core = external.elm_core()
    cfg = common.method_cfg
    path = consistency_path(common, concept)
    if path.is_file():
        records = load_consistency(path, cfg.dtype)
        if records is not None:
            return records
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lock_fh:
        fcntl.flock(lock_fh, fcntl.LOCK_EX)
        try:
            if path.is_file():
                records = load_consistency(path, cfg.dtype)
                if records is not None:
                    return records
            texts = list(forget)
            if cfg.consistency_max_samples > 0:
                texts = texts[:cfg.consistency_max_samples]
            desc = concept_description(concept, cfg.concept_descriptions)
            controls = generation_controls(model, tokenizer)
            log.info("ELM: generating %d fluency continuations (gamma=%g) for %r; stop %s, "
                     "suppress %s", len(texts), cfg.consistency_gamma, concept,
                     controls["stop_token_ids"], controls["suppress_token_ids"])
            model.eval()
            t0 = time.time()
            records = core.generate_consistency_data(
                model, tokenizer, texts, desc, seed=int(common.seed), min_len=cfg.min_len,
                gamma=cfg.consistency_gamma, action="erase", **controls)
            payload = {
                "format_version": CONSISTENCY_FORMAT_VERSION, "dtype": cfg.dtype,
                "stop_token_ids": controls["stop_token_ids"],
                "suppress_token_ids": controls["suppress_token_ids"],
                "model_name": common.model_name, "concept": concept,
                "concept_description": desc, "seed": int(common.seed),
                "gamma": float(cfg.consistency_gamma), "min_len": int(cfg.min_len),
                "max_len": int(cfg.max_len), "elapsed_s": round(time.time() - t0, 1),
                "records": records,
            }
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
            os.replace(tmp, path)
            log.info("ELM: wrote %d fluency records -> %s (%.0fs)", len(records), path,
                     payload["elapsed_s"])
            return records
        finally:
            fcntl.flock(lock_fh, fcntl.LOCK_UN)


# --------------------------------------------------------------------------- #
# Stage 2: unlearning                                                         #
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# Saved adapters (reused between the grid, validation and the final test)      #
# --------------------------------------------------------------------------- #

ADAPTER_FORMAT_VERSION = 1
# Settings that change what a cell trains (the grid axes are in the resume key).
_TRAINING_SETTINGS = ("lora_targets", "lora_dropout", "top_k", "temperature",
                      "erase_loss_scale", "retain_loss_scale", "consistence_loss_scale",
                      "use_erase_soft_loss", "use_retain_soft_loss", "grad_accumulation_steps",
                      "min_len", "max_len", "dtype")


def _sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
                          ).hexdigest()


def adapters_root(common: RunConfig, concept: str) -> Path:
    return RunPaths.from_config(common).train_concept(concept) / "adapters"


def save_adapter(peft_model: Any, path: Path, fingerprint: Dict[str, Any],
                 info: Dict[str, Any]) -> None:
    """Save the LoRA adapter (in the training dtype), its fingerprint and training info."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    save_verified(peft_model, tmp, save=lambda: peft_model.save_pretrained(str(tmp)))
    (tmp / "fingerprint.json").write_text(json.dumps(fingerprint, indent=2) + "\n")
    (tmp / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    shutil.rmtree(path, ignore_errors=True)
    os.replace(tmp, path)


def saved_adapter_info(path: Path, fingerprint: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The saved training info if ``path`` holds an adapter with this fingerprint, else None."""
    try:
        if json.loads((path / "fingerprint.json").read_text()) != fingerprint:
            return None
        if not any(path.glob("adapter_model.*")):
            return None
        return json.loads((path / "info.json").read_text())
    except (OSError, ValueError):
        return None


@torch.no_grad()
def update_survival(peft_model: Any, target_dtype: torch.dtype) -> Dict[str, float]:
    """How much of the LoRA update survives casting the merged weights to ``target_dtype``.

    Per adapted module, survival = ||cast(W + dW) - W|| / ||dW||: 1.0 keeps the
    update intact, 0.0 means rounding removes it. ``changed_median`` is the median
    fraction of weights the cast moves away from W. Call before merging.
    """
    from peft.tuners.lora import LoraLayer

    ratios, changed = [], []
    num_sq = den_sq = 0.0
    for module in peft_model.modules():
        if not isinstance(module, LoraLayer):
            continue
        for adapter in module.active_adapters:
            if adapter not in module.lora_A:
                continue
            w = module.get_base_layer().weight.float()
            dw = module.get_delta_weight(adapter).float()
            kept = (w + dw).to(target_dtype).float() - w
            den = float(dw.norm())
            if den == 0.0:
                continue
            num = float(kept.norm())
            ratios.append(num / den)
            changed.append(float((kept != 0).float().mean()))
            num_sq += num * num
            den_sq += den * den
    if not ratios:
        return {}
    r = torch.tensor(ratios)
    return {"modules": float(len(ratios)), "min": float(r.min()), "median": float(r.median()),
            "overall": math.sqrt(num_sq) / math.sqrt(den_sq),
            "changed_median": float(torch.tensor(changed).median())}


def epoch_logger(n_epochs: int, clock=time.monotonic):
    """``train_elm_lora``'s ``on_epoch_end``: one log line per epoch with the loss terms and time."""
    start = clock()

    def on_epoch_end(epoch: int, losses: Dict[str, float]) -> None:
        elapsed = clock() - start
        left = elapsed / epoch * (n_epochs - epoch)
        log.info("ELM: epoch %d/%d  erase %.4f  retain %.4f  fluency %.4f  elapsed %.1f min "
                 "(~%.1f min left)", epoch, n_epochs, losses["erase"], losses["retain"],
                 losses["consistence"], elapsed / 60, left / 60)

    return on_epoch_end


class ELMMethod(Method):
    """ELM: self-classifier-guided LoRA unlearning (HF, fine-tuning)."""

    name = "elm"
    requires_full_reload = True
    config_class = ElmConfig

    def __init__(self) -> None:
        self._working_model: Any = None
        self._forget: Optional[List[str]] = None
        self._retain: Optional[List[str]] = None
        self._last_adapter: Optional[Path] = None

    def validate_config(self, common: RunConfig) -> None:
        cfg = common.method_cfg
        if common.ember_step.enabled:
            raise ValueError("ELM runs without the EMBER embedding step; "
                             "set ember_step.enabled: false")
        if cfg.dtype not in _DTYPES:
            raise ValueError(f"elm.dtype must be one of {sorted(_DTYPES)}, got {cfg.dtype!r}")
        if cfg.lora_targets not in ("all", "mlp", "attn"):
            raise ValueError(f"elm.lora_targets must be all, mlp or attn, got {cfg.lora_targets!r}")
        bad = [s for s in cfg.eta_schedule_grid if s not in ("linear", "constant")]
        bad += [str(e.get("eta_schedule")) for e in cfg.extra_cells or []
                if e.get("eta_schedule", "linear") not in ("linear", "constant")]
        if bad:
            raise ValueError(f"elm eta schedules must be linear or constant, got {bad}")
        axis_keys = {k for k, _ in GRID_AXES}
        for extra in cfg.extra_cells or []:
            unknown = set(extra) - axis_keys
            if unknown:
                raise ValueError(f"elm.extra_cells: unknown keys {sorted(unknown)}; "
                                 f"allowed: {sorted(axis_keys)}")
        for key, attr in GRID_AXES:
            if key != "layer_band" and not getattr(cfg, attr):
                raise ValueError(f"elm.{attr} must not be empty")
        for lo, hi in layer_bands(cfg, common.model_name):
            if not 0 <= lo <= hi:
                raise ValueError(f"elm.layer_bands: bad band [{lo}, {hi}]")
        if cfg.train_samples < 1:
            raise ValueError("elm.train_samples must be >= 1")

    # ------------------------------------------------------------------ #
    def enumerate_hps(self, common: RunConfig) -> Iterable[Dict[str, Any]]:
        yield from grid_cells(common.method_cfg, common.model_name)

    def hp_key_columns(self) -> List[str]:
        # lora_alpha and dtype are in the key so a resumed grid never counts a cell
        # trained with another alpha or dtype as done.
        return ["eta", "eta_schedule", "lr", "lora_rank", "lora_alpha", "dtype",
                "layer_lo", "layer_hi", "train_samples"]

    def hp_columns(self) -> List[str]:
        return list(schema.ELM_HP_COLUMNS)

    def snapshot(self, hf_model: Any) -> Any:
        return None

    def restore(self, hf_model: Any, snap: Any) -> None:
        return None

    # ------------------------------------------------------------------ #
    def on_concept_start(self, hf_model: Any, concept: str, common: RunConfig) -> None:
        cfg = common.method_cfg
        self._forget, self._retain = build_elm_data(concept, seed=int(common.seed),
                                                    min_len=cfg.min_len, max_len=cfg.max_len)
        log.info("ELM: %d forget / %d retain texts; %d epochs (train_samples=%d)",
                 len(self._forget), len(self._retain), num_epochs(cfg, len(self._forget)),
                 cfg.train_samples)
        n_layers = n_decoder_layers(hf_model)
        for lo, hi in layer_bands(cfg, common.model_name):
            if hi >= n_layers:
                raise ValueError(f"ELM band [{lo}, {hi}] out of range for {n_layers} layers")

    def on_concept_end(self, hf_model: Any, concept: str, common: RunConfig) -> None:
        self._free_working_model()
        self._forget = self._retain = None

    def load_working_model(self, common: RunConfig) -> Tuple[Any, Any]:
        """A fresh model in ``elm.dtype`` (the working model and the frozen teacher)."""
        return load_hf_model(common.model_name, common.cache_dir,
                             dtype=_DTYPES[common.method_cfg.dtype])

    def add_lora(self, model: Any, hp: Dict[str, Any], common: RunConfig) -> Any:
        from peft import LoraConfig, get_peft_model
        cfg = common.method_cfg
        lo, hi = int(hp["layer_lo"]), int(hp["layer_hi"])
        model.requires_grad_(False)
        model.config.use_cache = False
        return get_peft_model(model, LoraConfig(
            r=int(hp["lora_rank"]), lora_alpha=float(hp["lora_alpha"]),
            layers_to_transform=list(range(lo, hi + 1)),
            target_modules=lora_target_modules(common.model_name, cfg.lora_targets),
            lora_dropout=cfg.lora_dropout, bias="none", task_type="CAUSAL_LM"))

    def train(self, peft_model: Any, tokenizer: Any, hp: Dict[str, Any], concept: str,
              common: RunConfig, consistency: Optional[List[Dict[str, str]]]) -> Dict[str, Any]:
        core = external.elm_core()
        cfg = common.method_cfg
        epochs = num_epochs(cfg, len(self._forget))
        tcfg = core.ELMTrainConfig(
            eta=float(hp["eta"]), eta_schedule=str(hp["eta_schedule"]),
            top_k=cfg.top_k or None, temperature=cfg.temperature or None,
            erase_loss_scale=cfg.erase_loss_scale, retain_loss_scale=cfg.retain_loss_scale,
            consistence_loss_scale=cfg.consistence_loss_scale,
            use_erase_soft_loss=cfg.use_erase_soft_loss,
            use_retain_soft_loss=cfg.use_retain_soft_loss, lr=float(hp["lr"]),
            grad_accumulation_steps=cfg.grad_accumulation_steps, num_epochs=epochs,
            seed=int(common.seed))
        desc = concept_description(concept, cfg.concept_descriptions)
        log.info("ELM: train eta=%g/%s lr=%g rank=%d alpha=%g layers=[%d,%d] epochs=%d "
                 "(%d forget texts) concept=%r", tcfg.eta, tcfg.eta_schedule, tcfg.lr,
                 int(hp["lora_rank"]), float(hp["lora_alpha"]), int(hp["layer_lo"]),
                 int(hp["layer_hi"]), epochs, len(self._forget), desc)
        torch.manual_seed(int(common.seed))
        with torch.enable_grad():
            losses = core.train_elm_lora(peft_model, tokenizer, self._forget, self._retain,
                                         desc, tcfg, consistency_data=consistency,
                                         on_epoch_end=epoch_logger(epochs))
        log.info("ELM: mean losses %s", {k: round(v, 4) for k, v in losses.items()})
        return {"num_epochs": epochs, "loss_erase": losses["erase"],
                "loss_retain": losses["retain"], "loss_consistence": losses["consistence"]}

    def adapter_fingerprint(self, hp: Dict[str, Any], concept: str, common: RunConfig,
                            consistency: Optional[List[Dict[str, str]]]) -> Dict[str, Any]:
        """Everything that determines the trained adapter of this cell."""
        cfg = common.method_cfg
        return {
            "format_version": ADAPTER_FORMAT_VERSION,
            "model_name": common.model_name, "concept": concept, "seed": int(common.seed),
            "cell": list(schema.hp_key(hp, self.hp_key_columns())),
            "num_epochs": num_epochs(cfg, len(self._forget)),
            "settings": {k: getattr(cfg, k) for k in _TRAINING_SETTINGS},
            "concept_description": concept_description(concept, cfg.concept_descriptions),
            "data_sha256": _sha256([self._forget, self._retain]),
            "consistency_sha256": _sha256(consistency) if consistency is not None else None,
        }

    def merge_for_eval(self, peft_model: Any, eval_dtype: torch.dtype, common: RunConfig) -> Any:
        """Merge the LoRA in elm.dtype, then cast to the pipeline's dtype."""
        if next(peft_model.parameters()).dtype != eval_dtype:
            s = update_survival(peft_model, eval_dtype)
            if s:
                log.info("ELM: LoRA update surviving the cast %s -> %s over %d modules: "
                         "min %.4f, median %.4f, overall %.4f; median fraction of weights "
                         "changed %.4f", common.method_cfg.dtype, eval_dtype, int(s["modules"]),
                         s["min"], s["median"], s["overall"], s["changed_median"])
        merged = peft_model.merge_and_unload().to(eval_dtype)
        merged.eval()
        return merged

    # ------------------------------------------------------------------ #
    def apply(self, hf_model: Any, tokenizer: Any, hp: Dict[str, Any],
              concept: str, common: RunConfig) -> Dict[str, Any]:
        cfg = common.method_cfg
        self._free_working_model()
        model, work_tok = self.load_working_model(common)
        consistency = None
        if cfg.consistence_loss_scale != 0:
            path = consistency_path(common, concept)
            if not path.is_file() and not cfg.generate_consistency_if_missing:
                raise FileNotFoundError(f"ELM fluency data missing: {path}. Run "
                                        "scripts/prepare_elm_consistency.py first or set "
                                        "elm.generate_consistency_if_missing: true")
            consistency = build_consistency_data(model, work_tok, common, concept, self._forget)
        # A cell trained before (grid -> validation -> final test) with the same
        # fingerprint is loaded instead of trained again; the merge and the cast are
        # deterministic, so the evaluated model is exactly the one the grid scored.
        fingerprint = self.adapter_fingerprint(hp, concept, common, consistency)
        path = adapters_root(common, concept) / _sha256(fingerprint)[:16]
        info = saved_adapter_info(path, fingerprint)
        if info is not None:
            from peft import PeftModel
            model.requires_grad_(False)
            model.config.use_cache = False
            peft_model = PeftModel.from_pretrained(model, str(path))
            log.info("ELM: reusing this cell's trained adapter <- %s", path)
        else:
            peft_model = self.add_lora(model, hp, common)
            info = self.train(peft_model, work_tok, hp, concept, common, consistency)
            path.parent.mkdir(parents=True, exist_ok=True)
            save_adapter(peft_model, path, fingerprint, info)
            log.info("ELM: saved this cell's adapter -> %s", path)
        self._last_adapter = path
        self._working_model = self.merge_for_eval(peft_model, hf_model.dtype, common)
        return dict(info)

    def after_final_test(self, concept: str, common: RunConfig) -> None:
        """Delete the concept's other saved adapters unless elm.keep_adapters."""
        if common.method_cfg.keep_adapters:
            return
        root = adapters_root(common, concept)
        if self._last_adapter is None or self._last_adapter.parent != root:
            # This run did not apply this concept's selected cell (summary-only resume).
            log.info("ELM: no selected adapter for %r in this run; leaving its adapters", concept)
            return
        for path in sorted(root.glob("*")) if root.is_dir() else []:
            if path.is_dir() and path != self._last_adapter:
                shutil.rmtree(path, ignore_errors=True)
        log.info("ELM: kept only the selected cell's adapter under %s", root)

    def get_model_to_eval(self) -> Optional[Any]:
        return self._working_model

    def _free_working_model(self) -> None:
        if self._working_model is not None:
            try:
                self._working_model.to("cpu")
            except Exception:
                pass
            del self._working_model
            self._working_model = None
            torch.cuda.empty_cache()


register(ELMMethod())
