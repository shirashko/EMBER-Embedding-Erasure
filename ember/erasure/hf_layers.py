"""HF decoder layer access helpers for causal LMs."""
from __future__ import annotations

from typing import Any, Sequence

def decoder_layers(hf_model: Any) -> Sequence[Any]:
    """Return the transformer block ModuleList for a causal LM."""
    if hasattr(hf_model, "model") and hasattr(hf_model.model, "layers"):
        return hf_model.model.layers
    raise AttributeError(
        f"Could not find decoder layers on {type(hf_model).__name__}"
    )


def n_decoder_layers(hf_model: Any) -> int:
    return len(decoder_layers(hf_model))


def rmu_module_str(hf_model: Any) -> str:
    """Format string for WMDP RMU ``eval(module_str.format(...))``."""
    if hasattr(hf_model, "model") and hasattr(hf_model.model, "layers"):
        return "{model_name}.model.layers[{layer_id}]"
    raise AttributeError(
        f"Could not build RMU module_str for {type(hf_model).__name__}"
    )
