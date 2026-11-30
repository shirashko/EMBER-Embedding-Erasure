"""Model families and per-model facts, decided in one place.

Every "which model is this?" question goes through :func:`model_family` or
:func:`get_spec` instead of ad-hoc substring checks. Methods keep their
per-family presets in tables keyed by :attr:`ModelSpec.family`.

Supported families:

- ``gemma``: Gemma-2 instruct models.
- ``llama``: Llama-3 instruct models.

Keep this module free of heavy imports.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

FAMILIES = ("gemma", "llama")
# Substrings that identify each family, checked in this order.
_MATCHERS = (
    ("llama", ("llama",)),
    ("gemma", ("gemma",)),
)


def model_family(model_name: str, *, strict: bool = True) -> Optional[str]:
    """Family of ``model_name`` (an HF id or a path containing one).

    With ``strict=False`` an unrecognised name returns None instead of raising.
    """
    name = str(model_name).lower()
    for family, tokens in _MATCHERS:
        if any(t in name for t in tokens):
            return family
    if strict:
        raise ValueError(f"Unsupported model {model_name!r}: expected Gemma-2 or Llama-3")
    return None


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str

    @property
    def unties_lm_head(self) -> bool:
        """Gemma-2 ties lm_head to the embeddings; the loader gives lm_head its own copy."""
        return "gemma-2" in self.name.lower()

    @property
    def scales_embeddings(self) -> bool:
        """Gemma multiplies token embeddings by sqrt(d_model) in the forward pass."""
        return self.family == "gemma"


def get_spec(model_name: str) -> ModelSpec:
    return ModelSpec(name=str(model_name), family=model_family(model_name))


__all__ = ["FAMILIES", "ModelSpec", "get_spec", "model_family"]
