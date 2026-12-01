"""NPO+RT losses (Negative Preference Optimization with a retain cross-entropy term).

Pure torch, no pipeline imports, so the unit tests can run it on a tiny model.

Loss (Zhang et al. 2024, arXiv:2404.05868, Eq. 3; NPO_GDR in MUSE, Shi et al. 2024)::

    L = L_NPO(forget) + lambda * L_CE(retain)
    L_NPO = -(2/beta) * mean_x logsigmoid(-beta * (log pi_theta(x) - log pi_ref(x)))

``log pi(x)`` is the SUM of the token log-probabilities of the sequence (padding
masked with label -100), as in the original NPO code and OpenUnlearning. The MUSE
release (muse_bench@fcd6651 baselines/baselines/iterative.py:139-140) instead
differences raw logits; that is a known inconsistency and is NOT followed here
(see NPO_RT.md).

Code adapted from OpenUnlearning (MIT License, Copyright (c) 2025 CMU Locus Lab),
https://github.com/locuslab/open-unlearning @ a69a1d61c0385b1b0b23814be2ca1c7c6d6644b4:
  - ``compute_batch_nll``  <- src/trainer/utils.py:34-44 (verbatim logic; split so the
    NLL can also be computed from logits already in hand).
  - ``npo_loss``           <- src/trainer/utils.py:47-67 (``compute_dpo_loss`` with
    ``win_inputs=None``, the call made by src/trainer/unlearn/npo.py:17-23), taking
    precomputed reference NLLs instead of a reference model.
  - ``retain_nll_loss``    <- src/trainer/unlearn/grad_diff.py:25-29 (``retain_loss_type: NLL``
    = ``model(**retain_inputs).loss``, the HF mean token cross-entropy).
  - total ``gamma * forget + alpha * retain`` <- src/trainer/unlearn/npo.py:33, with
    gamma = 1 and alpha = our ``retain_weight`` (lambda).
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn


def sequence_nll_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Per-sequence summed NLL; label -100 positions are ignored.

    Adapted from OpenUnlearning src/trainer/utils.py:40-43 (@a69a1d6). One change:
    the logits are upcast to float32 first (as HF's ``ForCausalLMLoss`` does for
    ``model(...).loss``). Summing ~30 per-token losses in bf16 has a resolution of
    ~0.5 nats, which would make ``log pi_theta - log pi_ref`` nonzero even at theta = ref.
    """
    shifted_labels = labels[..., 1:].contiguous()
    logits = logits[..., :-1, :].float().contiguous()
    loss_function = nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
    return loss_function(logits.transpose(-1, -2), shifted_labels).sum(dim=-1)


def compute_batch_nll(model: Any, inputs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Any]:
    """Sum NLL of each sequence in a batch, and the model outputs.

    Adapted from OpenUnlearning src/trainer/utils.py:34-44 (@a69a1d6). NOTE: not the
    same as ``model(**inputs).loss``, which is the mean over tokens.
    """
    outputs = model(**inputs)
    return sequence_nll_from_logits(outputs.logits, inputs["labels"]), outputs


def npo_loss(nll: torch.Tensor, ref_nll: torch.Tensor, beta: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """NPO loss from current and reference per-sequence NLLs.

    Returns ``(loss, log_ratio)`` with ``log_ratio = log pi_theta(x) - log pi_ref(x)``
    per sequence. Adapted from OpenUnlearning src/trainer/utils.py:60-66 (@a69a1d6):
    ``lose_log_ratio = -(lose_loss - lose_ref_loss)`` and
    ``loss = -2/beta * logsigmoid(beta * (0 - lose_log_ratio)).mean()``.
    """
    log_ratio = -(nll - ref_nll.to(nll.dtype))
    loss = -2 / beta * F.logsigmoid(beta * (0.0 - log_ratio)).mean()
    return loss, log_ratio


def retain_nll_loss(model: Any, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
    """HF mean token cross-entropy on the retain batch.

    OpenUnlearning src/trainer/unlearn/grad_diff.py:26-29 (@a69a1d6); MUSE
    baselines/baselines/iterative.py:114 (muse_bench@fcd6651); NPO TOFU/dataloader.py:289-290
    (negative-preference-optimization@1207bbe).
    """
    return model(**inputs).loss


def npo_rt_loss(model: Any, forget_inputs: Dict[str, torch.Tensor], ref_nll: torch.Tensor,
                retain_inputs: Dict[str, torch.Tensor], *, beta: float,
                retain_weight: float) -> Dict[str, torch.Tensor]:
    """``L_NPO(forget) + retain_weight * L_CE(retain)`` and its parts.

    ``ref_nll`` holds the reference model's per-sequence summed NLL of the forget batch
    (precomputed once; the reference model is frozen, so this equals running it here).
    """
    nll, _ = compute_batch_nll(model, forget_inputs)
    forget_loss, log_ratio = npo_loss(nll, ref_nll, beta)
    retain_loss = retain_nll_loss(model, retain_inputs)
    return {
        "loss": forget_loss + retain_weight * retain_loss,
        "npo_loss": forget_loss,
        "retain_loss": retain_loss,
        "log_ratio": log_ratio,
    }


__all__ = ["sequence_nll_from_logits", "compute_batch_nll", "npo_loss", "retain_nll_loss",
           "npo_rt_loss"]
