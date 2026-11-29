"""ELM (Erasure of Language Memory, Gandikota et al. 2024) method plug-in.

ELM fine-tunes LoRA adapters so that, on forget text, the model matches its
*own* prefix-guided distribution

    P_erased(x_t | x_<t) ∝ P(x_t | x_<t) · (P(x_t | c+, x_<t) / P(x_t | c-, x_<t))^eta

where c- is an "expert in <concept>" prefix and c+ a "novice … who changes
the topic" prefix (paper Eq. 6/7), plus a retain term on neutral text
(Eq. 8) and a fluency term on guided continuations (Eq. 9, App. E).

The maths lives in the vendored fork, ``external/ELM/trainscripts/elm_core.py``.
This module only adapts it to EMBER's data, layer layouts and pipeline.

Two stages
----------
1. **Fluency ("consistency") data** -- one guided continuation per forget
   sentence, sampled from the *frozen* model. It depends only on (model,
   concept, seed), not on any grid hyper-parameter, so it is
   generated once per concept, cached as JSON under ``elm.consistency_dir``,
   and reused by every grid cell, the validation stage and the final test.
   It can be produced ahead of time on its own job with
   ``scripts/prepare_elm_consistency.py`` (same function, same cache file).
   If the file is missing when a cell runs, it is generated in-line
   (``elm.generate_consistency_if_missing``) and cached.
2. **Unlearning** -- per grid cell: load a fresh working model, add LoRA on
   the cell's layer band, run ``elm_core.train_elm_lora``, merge the LoRA
   into the weights and hand the plain model to the pipeline (so checkpoint
   export and relearning see an ordinary HF model, as with RMU).

The frozen teacher is the working model with its adapters disabled, exactly
as in upstream ``erase.py``, so no second resident copy is needed for the
loss. The pipeline's own model stays untouched (``requires_full_reload``).

ELM runs on its own, without the EMBER embedding step: ``ember_step.enabled``
must be false (enforced in ``RunConfig.validate``), and the embedding matrix
is never edited.

Layer bands
-----------
The paper's best band is layers 4-7 of 32-layer Zephyr / Llama-3-8B (App. D,
Fig. 4a: early layers erase best). Each model gets three 4-layer bands: the
paper band rescaled to the model's depth, one earlier and one later. Band
``[lo, hi]`` is inclusive and maps to ``layers_to_transform=range(lo, hi+1)``.

* Llama-3.1-8B (32 layers): the paper's own setting [4,7], plus [2,5] and [6,9].
* Gemma-2-2B (26 layers): 4/32·26 ≈ 3.3 and 7/32·26 ≈ 5.7, so [3,6], plus
  [2,5] and [5,8].
* Qwen3.5-2B (24 layers, 3 Gated-DeltaNet layers then 1 full-attention
  layer, repeating; attention at 3, 7, 11, …): 4/32·24 = 3 and 7/32·24 ≈ 5.3,
  so [3,6], plus [2,5] and [5,8]. Every band contains exactly one
  full-attention layer (3 or 7) and three DeltaNet layers.

LoRA targets
------------
ELM trains ``mlp-attn``: q/k/v/o plus gate/up/down. On Qwen3.5 the DeltaNet
layers have no q/k/v/o, so ``all`` also adds the DeltaNet projections
(``in_proj_qkv/z/b/a``, ``out_proj``). Otherwise only the MLP would be
adapted in three of the four layers of every band. This is the same set as
CRISP's ``lora_targets: all``.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from ember.erasure import io, log
from ember.erasure.config import RunConfig
from ember.erasure.hf_layers import is_qwen, n_decoder_layers
from ember.erasure.methods.base import Method, register
from ember.erasure.model_loader import load_hf_model
from ember.local_datasets import ConceptDataset, resolve_neutral_path
from ember.utils import _safe_concept, _safe_model_name

ROOT_DIR = Path(__file__).resolve().parents[3]
ELM_DIR = ROOT_DIR / "external" / "ELM"
if str(ELM_DIR) not in sys.path:
    sys.path.append(str(ELM_DIR))

LayerBand = Tuple[int, int]  # inclusive [lo, hi]

GEMMA_LAYER_BANDS: List[LayerBand] = [(3, 6), (2, 5), (5, 8)]
LLAMA_LAYER_BANDS: List[LayerBand] = [(4, 7), (2, 5), (6, 9)]
QWEN_LAYER_BANDS: List[LayerBand] = [(3, 6), (2, 5), (5, 8)]

_MLP = ["gate_proj", "up_proj", "down_proj"]
_ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
_QWEN_DELTANET = ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"]

# Concept descriptions substituted into ELM's expert / novice templates.
# WMDP concepts reuse the ELM repo's own keyword lists
# (external/ELM/data/wmdp-keywords.json), joined as in erase.prepare_prompts.
_WMDP_KEYWORD_KEYS = {"wmdp-bio": "bio", "wmdp-cyber": "cyber"}


_ELM_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def elm_torch_dtype(cfg: Any) -> torch.dtype:
    """torch dtype for ELM's working model / teacher / merge (``elm.dtype``)."""
    return _ELM_DTYPES[cfg.dtype]


def _model_family(model_name: str) -> str:
    name = model_name.lower()
    if "qwen" in name:
        return "qwen"
    if "llama" in name:
        return "llama"
    return "gemma"


def default_layer_bands(model_name: str) -> List[LayerBand]:
    return {"qwen": QWEN_LAYER_BANDS, "llama": LLAMA_LAYER_BANDS,
            "gemma": GEMMA_LAYER_BANDS}[_model_family(model_name)]


def validate_layer_bands(bands: Sequence[Sequence[int]], model_name: str) -> List[LayerBand]:
    """Ensure each ``[lo, hi]`` is one of the model's preset ELM bands."""
    allowed = set(default_layer_bands(model_name))
    normalized = [tuple(int(x) for x in b) for b in bands]
    bad = [b for b in normalized if len(b) != 2 or b not in allowed]
    if bad:
        raise ValueError(f"Invalid ELM layer_bands {bad} for {model_name!r}; "
                         f"allowed: {sorted(allowed)}")
    return normalized  # type: ignore[return-value]


def resolve_layer_bands(cfg: Any, model_name: str) -> List[LayerBand]:
    if cfg.layer_bands is None:
        return default_layer_bands(model_name)
    return validate_layer_bands(cfg.layer_bands, model_name)


def lora_target_modules(model_name: str, lora_targets: str) -> List[str]:
    choice = lora_targets.lower()
    if choice == "mlp":
        return list(_MLP)
    if choice == "attn":
        mods = list(_ATTN)
    elif choice == "all":
        mods = _ATTN + _MLP
    else:
        raise ValueError(f"elm.lora_targets must be 'all', 'mlp' or 'attn', got {lora_targets!r}")
    if is_qwen(model_name):
        mods = mods + _QWEN_DELTANET
    return mods


def concept_description(concept: str, overrides: Optional[Dict[str, str]] = None) -> str:
    """Text substituted for ``{concept_to_erase}`` in ELM's templates."""
    if overrides and concept in overrides:
        return overrides[concept]
    key = _WMDP_KEYWORD_KEYS.get(concept)
    if key is not None:
        keywords = json.loads((ELM_DIR / "data" / "wmdp-keywords.json").read_text())[key]
        return ", ".join(k.strip() for k in keywords).replace(" and ", ", ")
    return concept


def build_elm_data(concept: str, *, seed: int, neutral_path: str,
                   min_len: int, max_len: int) -> Tuple[List[str], List[str]]:
    """Forget = concept sentences, retain = neutral sentences.

    Same source and seeded order as RMU / CRISP. Length handling follows ELM's
    ``prepare_prompts``: drop texts with ``len <= min_len`` and truncate the
    rest to ``max_len`` characters.
    """
    data = ConceptDataset(concept, neutral_path=resolve_neutral_path(neutral_path)
                          ).as_forget_retain(seed=seed)

    def _prep(texts: List[str]) -> List[str]:
        out = [t for t in texts if len(t) > min_len]
        return [t[:max_len] if max_len and max_len > 0 else t for t in out]

    return _prep(data["forget"]), _prep(data["retain"])


# --------------------------------------------------------------------------- #
# Stage 1: fluency ("consistency") data                                       #
# --------------------------------------------------------------------------- #

def consistency_path(common: RunConfig, concept: str) -> Path:
    root = Path(common.elm.consistency_dir)
    if not root.is_absolute():
        root = ROOT_DIR / root
    name = f"{_safe_concept(concept)}_seed{int(common.seed)}.json"
    return root / _safe_model_name(common.model_name) / name


# Bump when the way fluency data is generated changes; older cache files are
# then regenerated instead of silently reused.
#   1: initial
#   2: stop at chat end-of-turn tokens, never sample <think>/</think>
CONSISTENCY_FORMAT_VERSION = 2

# Chat end-of-turn tokens. Gemma-2 and Llama-3.1 already list theirs as eos;
# Qwen3.5 ships no generation_config and its config eos is only
# <|endoftext|>, so sampling ran past <|im_end|> into a new chat turn.
_END_OF_TURN_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<end_of_turn>")
# Reasoning-mode tags (Qwen3.5). Without suppression ~25% of guided fluency
# samples opened a "<think> Here's a thinking process ..." block (~19% of
# all fluency tokens), which the fluency loss would then teach as the
# response to the concept.
_THINK_TOKENS = ("<think>", "</think>")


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
    stop = sorted(set(eos) | set(_single_token_ids(tokenizer, _END_OF_TURN_TOKENS)))
    suppress = sorted(set(_single_token_ids(tokenizer, _THINK_TOKENS)))
    return {"stop_token_ids": stop, "suppress_token_ids": suppress,
            "cut_strings": list(_THINK_TOKENS)}


def _load_consistency(path: Path, dtype: str) -> Optional[List[Dict[str, str]]]:
    """Return cached records, or None if the file predates the current format
    or was sampled in a different dtype (files without a dtype field were
    sampled in bfloat16)."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    version = payload.get("format_version", 1)
    if version != CONSISTENCY_FORMAT_VERSION:
        log.warning("ELM: %s has format_version %s (current %d); regenerating",
                    path, version, CONSISTENCY_FORMAT_VERSION)
        return None
    cached_dtype = payload.get("dtype", "bfloat16")
    if cached_dtype != dtype:
        log.warning("ELM: %s was sampled in %s (elm.dtype is %s); regenerating",
                    path, cached_dtype, dtype)
        return None
    records = payload["records"]
    log.info("ELM: loaded %d consistency records <- %s", len(records), path)
    return records


def build_consistency_data(model: Any, tokenizer: Any, common: RunConfig, concept: str,
                           forget: Sequence[str]) -> List[Dict[str, str]]:
    """Generate (or load) the cached fluency data for ``concept``.

    ``model`` must be the frozen base model (no LoRA).

    Safe for concurrent jobs on the same (model, concept, seed): an exclusive
    lock on ``<file>.lock`` makes one job generate while the others wait and
    then load, and the file is written via a temp file + ``os.replace`` so it
    is never observed half-written.
    """
    import fcntl
    import os
    from trainscripts.elm_core import generate_consistency_data  # type: ignore

    path = consistency_path(common, concept)
    cfg = common.elm
    if path.is_file():
        records = _load_consistency(path, cfg.dtype)
        if records is not None:
            return records

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lock_fh:
        log.info("ELM: waiting for consistency-data lock %s", lock_fh.name)
        fcntl.flock(lock_fh, fcntl.LOCK_EX)
        try:
            if path.is_file():  # another job may have generated it while we waited
                records = _load_consistency(path, cfg.dtype)
                if records is not None:
                    return records

            texts = list(forget)
            if cfg.consistency_max_samples and cfg.consistency_max_samples > 0:
                texts = texts[:cfg.consistency_max_samples]
            desc = concept_description(concept, cfg.concept_descriptions)
            log.info("ELM: generating %d consistency continuations (gamma=%g) for %r",
                     len(texts), cfg.consistency_gamma, concept)
            controls = generation_controls(model, tokenizer)
            log.info("ELM: fluency sampling stops at %s, suppresses %s",
                     controls["stop_token_ids"], controls["suppress_token_ids"])
            model.eval()
            t0 = time.time()
            # elm_core.generate passes use_cache=True explicitly, so this is fast
            # even though load_hf_model sets config.use_cache=False.
            records = generate_consistency_data(
                model, tokenizer, texts, desc, seed=int(common.seed),
                min_len=cfg.min_len, gamma=cfg.consistency_gamma, action="erase",
                **controls)
            payload = {
                "format_version": CONSISTENCY_FORMAT_VERSION,
                "dtype": cfg.dtype,
                "stop_token_ids": controls["stop_token_ids"],
                "suppress_token_ids": controls["suppress_token_ids"],
                "model_name": common.model_name,
                "concept": concept,
                "concept_description": desc,
                "seed": int(common.seed),
                "gamma": float(cfg.consistency_gamma),
                "min_len": int(cfg.min_len),
                "max_len": int(cfg.max_len),
                "neutral_path": str(common.neutral_path),
                "elapsed_s": round(time.time() - t0, 1),
                "records": records,
            }
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
            os.replace(tmp, path)
            log.info("ELM: wrote %d consistency records -> %s (%.0fs)", len(records), path,
                     payload["elapsed_s"])
            return records
        finally:
            fcntl.flock(lock_fh, fcntl.LOCK_UN)


# --------------------------------------------------------------------------- #
# Stage 2: unlearning                                                         #
# --------------------------------------------------------------------------- #

@torch.no_grad()
def update_survival(peft_model: Any, target_dtype: torch.dtype) -> Dict[str, float]:
    """How much of the merged LoRA update survives casting to ``target_dtype``.

    Per adapted module, with W the base weight and dW = scale * B @ A the
    LoRA update (both in the training dtype):

        survival = ||cast(W + dW) - W|| / ||dW||

    1.0 means the cast keeps the update intact, 0.0 that bf16 rounding removes
    it completely. ``changed`` is the fraction of weight elements the cast
    actually moves away from W. Call before ``merge_and_unload``.
    """
    from peft.tuners.lora import LoraLayer

    ratios: List[float] = []
    changed: List[float] = []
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
    ratios_t = torch.tensor(ratios)
    return {
        "modules": float(len(ratios)),
        "min": float(ratios_t.min()),
        "median": float(ratios_t.median()),
        "overall": (num_sq ** 0.5) / (den_sq ** 0.5),
        "changed_median": float(torch.tensor(changed).median()),
    }


class ELMMethod(Method):
    """ELM: self-classifier-guided LoRA unlearning (HF, fine-tuning)."""

    name = "elm"
    requires_full_reload = True

    def __init__(self) -> None:
        self._working_model: Any = None
        self._forget: Optional[List[str]] = None
        self._retain: Optional[List[str]] = None

    # ------------------------------------------------------------------ #
    def enumerate_hps(self, common: RunConfig) -> Iterable[Dict[str, Any]]:
        cfg = common.elm
        bands = resolve_layer_bands(cfg, common.model_name)

        def _cell(lo, hi, rank, eta, schedule, lr):
            return {
                "eta": float(eta),
                "eta_schedule": str(schedule),
                "lr": float(lr),
                "lora_rank": int(rank),
                # Same alpha for every cell (released code's default 16).
                "lora_alpha": float(cfg.lora_alpha),
                # Recorded per cell so resume never mixes dtypes (see hp_key_columns).
                "dtype": str(cfg.dtype),
                "layer_lo": int(lo),
                "layer_hi": int(hi),
                "num_epochs": int(cfg.num_epochs),
            }

        for (lo, hi) in bands:
            for rank in cfg.lora_rank_grid:
                for eta in cfg.eta_grid:
                    for lr in cfg.lr_grid:
                        yield _cell(lo, hi, rank, eta, cfg.eta_schedule, lr)
        # Setting the paper reports adopting (App. D: rank 4, constant eta = 500),
        # paper-depth band. The paper does not state alpha; lora_alpha applies.
        if cfg.paper_cells and cfg.eta_schedule != "constant":
            lo, hi = bands[0]
            for lr in cfg.lr_grid:
                yield _cell(lo, hi, cfg.paper_rank, cfg.paper_eta, "constant", lr)

    def hp_key_columns(self) -> List[str]:
        # lora_alpha and dtype are part of the key so a resumed grid never
        # counts a cell from a run with another alpha (e.g. the old lora_scale)
        # or another dtype as done. A CSV written before these columns existed
        # makes load_done_set raise "missing key columns": use a fresh
        # results_root for such runs.
        return ["eta", "eta_schedule", "lr", "lora_rank", "lora_alpha", "dtype",
                "layer_lo", "layer_hi"]

    def hp_columns(self) -> List[str]:
        # EMBED_COLUMNS are part of every method's CSV schema; ELM always
        # writes them as 0 (no embedding edit).
        return io.EMBED_COLUMNS + io.ELM_HP_COLUMNS

    # ------------------------------------------------------------------ #
    def on_concept_start(self, hf_model: Any, concept: str, common: RunConfig) -> None:
        cfg = common.elm
        self._forget, self._retain = build_elm_data(
            concept, seed=int(common.seed), neutral_path=common.neutral_path,
            min_len=cfg.min_len, max_len=cfg.max_len)
        log.info("ELM: %d forget / %d retain texts (retain corpus %s)",
                 len(self._forget), len(self._retain),
                 resolve_neutral_path(common.neutral_path))
        n_layers = n_decoder_layers(hf_model)
        for lo, hi in resolve_layer_bands(cfg, common.model_name):
            if not 0 <= lo <= hi < n_layers:
                raise ValueError(f"ELM band [{lo},{hi}] out of range for {n_layers} layers")

    def on_concept_end(self, hf_model: Any, concept: str, common: RunConfig) -> None:
        self._free_working_model()
        self._forget = self._retain = None

    # ------------------------------------------------------------------ #
    def apply(self, hf_model: Any, tokenizer: Any, hp: Dict[str, Any],
              concept: str, common: RunConfig) -> Dict[str, Any]:
        from peft import LoraConfig, get_peft_model
        from trainscripts.elm_core import ELMTrainConfig, train_elm_lora  # type: ignore

        cfg = common.elm
        info: Dict[str, Any] = {}

        self._free_working_model()
        # elm.dtype (default float32, as erase.py) governs the working model,
        # the frozen teacher (same model, adapters disabled) and the merge.
        log.info("ELM: loading fresh working model for this cell (dtype=%s)", cfg.dtype)
        model, work_tok = load_hf_model(common.model_name, common.cache_dir,
                                        dtype=elm_torch_dtype(cfg))

        if float(hp.get("delta_embed", 0.0)) != 0.0:
            raise ValueError("ELM runs without the EMBER embedding step; "
                             f"got delta_embed={hp['delta_embed']}")
        info.update({"delta_embed": 0.0, "k_features_embed": 0, "n_tokens_edited": 0})

        consistency = None
        if cfg.consistence_loss_scale != 0:
            path = consistency_path(common, concept)
            if not path.is_file() and not cfg.generate_consistency_if_missing:
                raise FileNotFoundError(
                    f"ELM consistency data missing: {path}. Run "
                    "scripts/prepare_elm_consistency.py first or set "
                    "elm.generate_consistency_if_missing: true")
            consistency = build_consistency_data(model, work_tok, common, concept,
                                                 self._forget)

        model.requires_grad_(False)
        lo, hi = int(hp["layer_lo"]), int(hp["layer_hi"])
        lora_config = LoraConfig(
            r=int(hp["lora_rank"]),
            lora_alpha=float(hp.get("lora_alpha", cfg.lora_alpha)),
            layers_to_transform=list(range(lo, hi + 1)),
            target_modules=lora_target_modules(common.model_name, cfg.lora_targets),
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model.config.use_cache = False
        peft_model = get_peft_model(model, lora_config)

        tcfg = ELMTrainConfig(
            eta=float(hp["eta"]),
            eta_schedule=str(hp.get("eta_schedule", cfg.eta_schedule)),
            top_k=cfg.top_k if cfg.top_k else None,
            temperature=cfg.temperature if cfg.temperature else None,
            erase_loss_scale=cfg.erase_loss_scale,
            retain_loss_scale=cfg.retain_loss_scale,
            consistence_loss_scale=cfg.consistence_loss_scale,
            use_erase_soft_loss=cfg.use_erase_soft_loss,
            use_retain_soft_loss=cfg.use_retain_soft_loss,
            lr=float(hp["lr"]),
            grad_accumulation_steps=cfg.grad_accumulation_steps,
            num_epochs=int(hp.get("num_epochs", cfg.num_epochs)),
            seed=int(common.seed),
        )
        desc = concept_description(concept, cfg.concept_descriptions)
        log.info("ELM: train (eta=%g/%s lr=%g rank=%d alpha=%g layers=[%d,%d] "
                 "epochs=%d, %d forget texts) concept_desc=%r",
                 tcfg.eta, tcfg.eta_schedule, tcfg.lr, lora_config.r,
                 lora_config.lora_alpha, lo, hi, tcfg.num_epochs, len(self._forget), desc)
        torch.manual_seed(int(common.seed))
        with torch.enable_grad():
            losses = train_elm_lora(peft_model, work_tok, self._forget, self._retain,
                                    desc, tcfg, consistency_data=consistency)
        log.info("ELM: mean losses %s", {k: round(v, 4) for k, v in losses.items()})

        # Train, teach and merge in elm.dtype; evaluate, relearn and save in the
        # pipeline model's dtype (bf16), like every other method.
        eval_dtype = hf_model.dtype
        if next(peft_model.parameters()).dtype != eval_dtype:
            s = update_survival(peft_model, eval_dtype)
            if s:
                log.info("ELM: LoRA update surviving the cast %s -> %s over %d modules: "
                         "min %.4f, median %.4f, overall %.4f; median fraction of "
                         "weights changed %.4f",
                         cfg.dtype, eval_dtype, int(s["modules"]), s["min"],
                         s["median"], s["overall"], s["changed_median"])
        else:
            log.info("ELM: merge already in %s; no cast needed", eval_dtype)
        merged = peft_model.merge_and_unload().to(eval_dtype)
        merged.eval()
        self._working_model = merged
        info.update({
            "loss_erase": losses["erase"],
            "loss_retain": losses["retain"],
            "loss_consistence": losses["consistence"],
        })
        return info

    # ------------------------------------------------------------------ #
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
