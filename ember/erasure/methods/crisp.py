"""CRISP method plug-in (SAE-based concept identification + LoRA unlearning).

Pipeline per concept:

1. Apply per-concept embed edit (if ``ember_step.enabled``) on the base HF
   model wrapped inside a CRISP object.
2. For each layer range ``(layer_lo, layer_hi, layer_step)``:
    a. Construct a fresh CRISP instance (loads SAEs for those layers).
    b. ``crisp.process_multi_texts_batch(forget, retain)`` -- one-time
       SAE-feature extraction for the concept.
    c. For each ``(k_features, alpha, lr)`` triplet:
        - ``crisp.unload_lora()`` -- drop the previous cell's LoRA.
        - ``unlearn_lora(...)`` -- train a new LoRA on this HP.
        - Eval, write row.

Cells within one layer-range share the SAE-loaded base model; only the
LoRA changes between cells. This is much cheaper than full reloads, so
CRISP sets :attr:`requires_full_reload = False` and instead manages its
own per-range cache on the instance.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

from ember import external
from ember.erasure import embed_edit, grid, log, schema
from ember.erasure.config import RunConfig
from ember.erasure.methods.base import Method, register
from ember.local_datasets import ConceptDataset
from ember.models import model_family

ROOT_DIR = Path(__file__).resolve().parents[3]

COHER_PROMPTS_PATH = ROOT_DIR / "data" / "coherency_prompts.json"

GEMMA_LAYER_RANGES: List[Tuple[int, int, int]] = [
    (4, 14, 2),
    (5, 15, 2),
    (4, 20, 2),
    (5, 21, 2),
]
LLAMA_LAYER_RANGES: List[Tuple[int, int, int]] = [
    (5, 19, 2),
    (4, 18, 2),
    (5, 29, 2),
    (4, 28, 2),
]
# Qwen3.5-2B: 24 layers. Same mid-depth bands as Gemma, capped at layer 23.
QWEN_LAYER_RANGES: List[Tuple[int, int, int]] = [
    (4, 14, 2),
    (5, 15, 2),
    (4, 20, 2),
    (5, 21, 2),
]


LAYER_RANGES = {
    "gemma": GEMMA_LAYER_RANGES,
    "llama": LLAMA_LAYER_RANGES,
    "qwen": QWEN_LAYER_RANGES,
}


def resolve_layer_ranges(cfg: Any, model_name: str) -> List[Tuple[int, int, int]]:
    """Configured ``(layer_lo, layer_hi, layer_step)`` ranges, or the model's presets when unset."""
    return grid.pin("CRISP layer_ranges", model_name,
                    LAYER_RANGES[model_family(model_name)], cfg.layer_ranges,
                    normalize=lambda r: tuple(int(x) for x in r))


def _layer_cache_valid(layer_path: Path) -> bool:
    """True when a layer dir already holds downloaded SAE weights."""
    if not layer_path.is_dir():
        return False
    return any(
        f.is_file() and f.suffix in (".pt", ".safetensors", ".npz", ".json")
        for f in layer_path.rglob("*")
    )


def _load_coherency_prompts(concept_name: str) -> List[str]:
    if not COHER_PROMPTS_PATH.exists():
        raise FileNotFoundError(f"Missing coherency prompts JSON: {COHER_PROMPTS_PATH}")
    mp = json.loads(COHER_PROMPTS_PATH.read_text(encoding="utf-8"))
    if concept_name not in mp:
        raise KeyError(f"Concept {concept_name!r} not in {COHER_PROMPTS_PATH}")
    prompts = mp[concept_name]
    if not isinstance(prompts, list) or len(prompts) < 20:
        raise ValueError(f"Need at least 20 coherency prompts for {concept_name!r}, "
                         f"got {len(prompts) if isinstance(prompts, list) else 'N/A'}")
    return prompts[:20]


def _download_saes_once(model_name: str, layer_ranges: List[Tuple[int, int, int]],
                        sae_cache: str) -> None:
    """Fetch any missing SAE checkpoints to ``external/CRISP/crisp/<sae_cache>/``."""
    JumpReLUSAE, QwenScopeTopkSae, TopkSae = external.crisp_sae_classes()

    all_layers = sorted({L for (lo, hi, st) in layer_ranges
                         for L in range(lo, hi + 1, st)})
    cache_dir = ROOT_DIR / "external" / "CRISP" / "crisp" / sae_cache
    cache_dir.mkdir(parents=True, exist_ok=True)

    # hf_hub_download writes to HF cache; use a writable dir if the shared
    # hub cache (HUGGINGFACE_HUB_CACHE) is read-only on compute nodes.
    hub_cache = os.environ.get("HF_HOME") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hub_cache:
        hub_path = Path(hub_cache)
        if not os.access(hub_path, os.W_OK):
            writable = Path.home() / "hf_cache"
            writable.mkdir(parents=True, exist_ok=True)
            os.environ["HF_HOME"] = str(writable)
            os.environ["HUGGINGFACE_HUB_CACHE"] = str(writable / "hub")

    sae_class = {"gemma": JumpReLUSAE, "llama": TopkSae,
                 "qwen": QwenScopeTopkSae}[model_family(model_name)]
    for layer in all_layers:
        layer_path = cache_dir / f"layer_{layer}"
        if _layer_cache_valid(layer_path):
            continue
        log.info("CRISP: downloading missing SAE for layer %d", layer)
        sae_class.download_and_save(layer=layer, save_path=cache_dir)


def _resolve_sae_cache(model_name: str, configured: str) -> str:
    family = model_family(model_name)
    if family == "qwen":
        return "qwen_sae_cache"
    if family == "llama" and configured == "gemma_sae_cache":
        return "llama_sae_cache"
    return configured


def _cap_text_len(texts: List[str], truncate_len: int) -> Tuple[List[str], int]:
    """Cut texts to ``truncate_len`` characters. 0 leaves them unchanged."""
    if not truncate_len or truncate_len <= 0:
        return texts, 0
    capped: List[str] = []
    n_cut = 0
    for text in texts:
        if len(text) > truncate_len:
            capped.append(text[:truncate_len].rstrip())
            n_cut += 1
        else:
            capped.append(text)
    return capped, n_cut


def _build_crisp_data(
        concept_name: str,
        max_len: int,
        seed: int,
        *,
        truncate_len: int = 0,
):
    data = ConceptDataset(concept_name).as_forget_retain(seed=seed)
    forget, retain = data["forget"], data["retain"]
    forget, n_forget = _cap_text_len(forget, truncate_len)
    retain, n_retain = _cap_text_len(retain, truncate_len)
    if truncate_len and truncate_len > 0:
        log.info(
            "CRISP: truncated %d forget and %d retain texts to %d characters",
            n_forget, n_retain, truncate_len,
        )
    if max_len and max_len > 0:
        forget = [s for s in forget if len(s) <= max_len]
        retain = [s for s in retain if len(s) <= max_len]
    return forget, retain


@dataclass
class CRISPConfig:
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


class CRISPMethod(Method):
    """CRISP: SAE-based concept feature identification + LoRA unlearning."""

    name = "crisp"
    requires_full_reload = False
    config_class = CRISPConfig

    def validate_config(self, common: RunConfig) -> None:
        cfg = common.method_cfg
        if cfg.lora_targets not in ("all", "mlp", "down"):
            raise ValueError("crisp.lora_targets must be 'all', 'mlp', or 'down', "
                             f"got {cfg.lora_targets!r}")
        if cfg.truncate_len < 0:
            raise ValueError(f"crisp.truncate_len must be >= 0, got {cfg.truncate_len}")
        if cfg.layer_ranges is not None:
            resolve_layer_ranges(cfg, common.model_name)

    def __init__(self) -> None:
        self._crisp: Any = None
        self._concept_for_crisp: Optional[str] = None
        self._range_for_crisp: Optional[Tuple[int, int, int]] = None
        self._embed_snap: Any = None
        self._forget: Optional[List[str]] = None
        self._retain: Optional[List[str]] = None
        self._coher: Optional[List[str]] = None
        self._saes_downloaded: bool = False

    # ------------------------------------------------------------------ #
    def enumerate_hps(self, common: RunConfig) -> Iterable[Dict[str, Any]]:
        cfg = common.method_cfg
        ranges = resolve_layer_ranges(cfg, common.model_name)
        for (lo, hi, step) in ranges:
            for k in cfg.k_features_grid:
                for alpha in cfg.alpha_grid:
                    for lr in cfg.lr_grid:
                        yield {
                            "k_features": int(k),
                            "alpha": float(alpha),
                            "lr": float(lr),
                            "layer_lo": int(lo),
                            "layer_hi": int(hi),
                            "layer_step": int(step),
                            "num_epochs": int(cfg.num_epochs),
                            "lora_rank": int(cfg.lora_rank),
                        }

    def hp_key_columns(self) -> List[str]:
        return ["delta_embed", "k_features", "alpha", "lr",
                "layer_lo", "layer_hi", "layer_step"]

    def hp_columns(self) -> List[str]:
        return schema.EMBED_COLUMNS + schema.CRISP_HP_COLUMNS

    # ------------------------------------------------------------------ #
    def on_concept_start(self, hf_model: Any, concept: str,
                         common: RunConfig) -> None:
        if not self._saes_downloaded:
            sae_cache = _resolve_sae_cache(common.model_name, common.method_cfg.sae_cache)
            layer_ranges = resolve_layer_ranges(common.method_cfg, common.model_name)
            _download_saes_once(common.model_name, layer_ranges, sae_cache)
            self._saes_downloaded = True

        max_len = common.method_cfg.max_len if hasattr(common.method_cfg, "max_len") else 2000
        truncate_len = int(getattr(common.method_cfg, "truncate_len", 0) or 0)
        self._forget, self._retain = _build_crisp_data(
            concept, max_len, int(common.seed),
            truncate_len=truncate_len,
        )
        self._coher = _load_coherency_prompts(concept)

    def on_concept_end(self, hf_model: Any, concept: str,
                       common: RunConfig) -> None:
        self._free_crisp()
        self._forget = self._retain = self._coher = None

    # ------------------------------------------------------------------ #
    def snapshot(self, hf_model: Any) -> Any:
        return None

    def restore(self, hf_model: Any, snap: Any) -> None:
        return None

    # ------------------------------------------------------------------ #
    def apply(
            self,
            hf_model: Any,
            tokenizer: Any,
            hp: Dict[str, Any],
            concept: str,
            common: RunConfig,
    ) -> Dict[str, Any]:
        api = external.crisp()
        CRISP, CRISPConfig = api.CRISP, api.CRISPConfig
        unlearn_lora, UnlearnConfig = api.unlearn_lora, api.UnlearnConfig

        layer_range = (int(hp["layer_lo"]), int(hp["layer_hi"]), int(hp["layer_step"]))
        layers = list(range(layer_range[0], layer_range[1] + 1, layer_range[2]))
        info: Dict[str, Any] = {}
        delta_embed = float(hp.get("delta_embed", 0.0))

        if (self._crisp is None
                or self._concept_for_crisp != concept
                or self._range_for_crisp != layer_range):
            self._free_crisp()
            log.info("CRISP: building wrapper for concept=%r range=%s", concept, layer_range)
            sae_cache = _resolve_sae_cache(common.model_name, common.method_cfg.sae_cache)
            os.environ.setdefault("CRISP_SAE_CACHE", sae_cache)
            self._crisp = CRISP(
                CRISPConfig(layers=layers, model_name=common.model_name, bf16=True),
            )
            base_model = self._crisp.model

            if delta_embed != 0.0:
                info.update(embed_edit.apply_concept_embed_edit_factored(
                    hf_model=base_model,
                    model_name=common.model_name,
                    concept_name=concept,
                    delta_embed=delta_embed,
                    rank=common.rank,
                    seed=common.seed,
                    ratio_thresh=common.feature_selection.ratio_thresh,
                ))
            else:
                info.update({"delta_embed": 0.0, "k_features_embed": 0,
                             "n_tokens_edited": 0})
            self._embed_snap = embed_edit.snapshot(base_model)

            # data_config=None disables CRISP's processed-features cache so
            # crisp and crisp+EMBER don't collide on the same filename.
            self._crisp.process_multi_texts_batch(
                text_target=self._forget, text_benign=self._retain,
                data_config=None, batch_size=common.method_cfg.batch_size,
            )
            self._concept_for_crisp = concept
            self._range_for_crisp = layer_range
        else:
            self._crisp.unload_lora()
            embed_edit.restore(self._crisp.model, self._embed_snap)
            info.update({"delta_embed": delta_embed,
                         "k_features_embed": 0, "n_tokens_edited": 0})

        ucfg = UnlearnConfig(
            data_type="concept",
            learning_rate=float(hp["lr"]),
            num_epochs=int(hp["num_epochs"]),
            batch_size=common.method_cfg.lora_batch_size,
            k_features=int(hp["k_features"]),
            alpha=float(hp["alpha"]),
            beta=common.method_cfg.beta,
            gamma=common.method_cfg.gamma,
            lora_rank=int(hp["lora_rank"]),
            lora_targets=common.method_cfg.lora_targets,
            save_model=False,
            verbose=None,
            coherency_prompts=self._coher,
        )
        log.info("CRISP: unlearn_lora (k=%d alpha=%g lr=%g range=%s lora_targets=%s)",
                 hp["k_features"], hp["alpha"], hp["lr"], layer_range,
                 common.method_cfg.lora_targets)
        # Qwen3.5 DeltaNet state must not be cached while LoRA backprop runs.
        if model_family(common.model_name) == "qwen":
            self._crisp.model.config.use_cache = False
        with torch.enable_grad():
            unlearn_lora(crisp=self._crisp,
                         text_target=self._forget,
                         text_benign=self._retain,
                         config=ucfg,
                         data_config=None)
        return info

    # ------------------------------------------------------------------ #
    def get_model_to_eval(self) -> Optional[Any]:
        return self._crisp.model if self._crisp is not None else None

    def _free_crisp(self) -> None:
        if self._crisp is not None:
            try:
                self._crisp.unload_lora()
            except Exception:
                pass
            try:
                self._crisp.model.to("cpu")
            except Exception:
                pass
            del self._crisp
            self._crisp = None
            self._embed_snap = None
            self._concept_for_crisp = None
            self._range_for_crisp = None
            torch.cuda.empty_cache()


register(CRISPMethod())
