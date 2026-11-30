"""Save a model with ``save_pretrained`` and check that the files on disk hold its weights.

Checkpoints are written to an NFS share. On a soft mount a write that times out can fail
without ``save_pretrained`` noticing, leaving blocks of the file unwritten (they read back
as zeros). :func:`save_verified` therefore:

1. fsyncs every saved file, so a failed write raises here instead of being lost;
2. drops the files' cached pages, so the check reads what the server holds, not the
   client's cache;
3. compares every saved tensor with the in-memory model, exactly (dtype, shape, values),
   and checks that every weight was saved (tied weights may be saved once);
4. on a mismatch, saves once more and checks again; if that fails too, raises.

PEFT models save only their adapter, so for them the expected tensors are the adapter's.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch

from ember.erasure import log
from ember.timing import Timer


def _is_peft(model: Any) -> bool:
    """Does ``save_pretrained`` save only an adapter? (A merged model keeps a ``peft_config``
    attribute but saves full weights, so the attribute alone is not enough.)"""
    try:
        from peft import PeftModel
    except ImportError:
        return False
    return isinstance(model, PeftModel) or bool(getattr(model, "_hf_peft_config_loaded", False))


def expected_tensors(model: Any) -> Dict[str, torch.Tensor]:
    """What ``save_pretrained`` should write: the adapter for PEFT models, else the state dict.

    ``save_pretrained`` writes weights in the checkpoint's original layout (e.g. Qwen3.5's
    text model is saved under ``model.language_model.*``), so the state dict goes through
    the same ``revert_weight_conversion`` it applies.
    """
    if _is_peft(model):
        from peft import get_peft_model_state_dict
        return get_peft_model_state_dict(model)
    state = model.state_dict()
    try:
        from transformers.core_model_loading import revert_weight_conversion
    except ImportError:          # older transformers: no conversion on save
        return state
    return revert_weight_conversion(model, dict(state))


def saved_weight_files(out_dir: Path, peft: bool) -> List[Path]:
    """The safetensors files a ``save_pretrained`` into ``out_dir`` produced."""
    if peft:
        return [out_dir / "adapter_model.safetensors"]
    index = out_dir / "model.safetensors.index.json"
    if index.is_file():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        return [out_dir / n for n in names]
    return [out_dir / "model.safetensors"]


def flush_and_drop_cache(paths: List[Path]) -> None:
    """fsync each file (raises on a failed write) and evict its pages from the page cache."""
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.fsync(fd)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def verify_saved(model: Any, out_dir: Path) -> List[str]:
    """Problems found comparing the saved files with ``model`` (empty list = exact match)."""
    from safetensors import safe_open

    peft = _is_peft(model)
    expected = expected_tensors(model)
    files = saved_weight_files(out_dir, peft)
    problems: List[str] = []
    missing_files = [f.name for f in files if not f.is_file()]
    if missing_files:
        return [f"missing file(s): {missing_files}"]
    flush_and_drop_cache([p for p in out_dir.iterdir() if p.is_file()])
    saved = set()
    for f in files:
        with safe_open(str(f), framework="pt", device="cpu") as h:
            for key in h.keys():
                saved.add(key)
                disk = h.get_tensor(key)
                if key not in expected:
                    problems.append(f"{f.name}: {key} is not a weight of the model")
                    continue
                mem = expected[key].detach().to("cpu")
                if disk.dtype != mem.dtype or disk.shape != mem.shape:
                    problems.append(f"{f.name}: {key} is {disk.dtype}{tuple(disk.shape)}, "
                                    f"expected {mem.dtype}{tuple(mem.shape)}")
                elif not torch.equal(disk, mem):
                    diff = disk != mem
                    zeros = int((diff & (disk == 0)).sum())
                    problems.append(f"{f.name}: {key} differs in {int(diff.sum())} of "
                                    f"{disk.numel()} values ({zeros} of them read back as 0)")
    # Weights not saved must be tied to (share storage with) a saved one.
    saved_ptrs = {expected[k].data_ptr() for k in saved if k in expected}
    unsaved = [k for k, v in expected.items() if k not in saved and v.data_ptr() not in saved_ptrs]
    if unsaved:
        problems.append(f"{len(unsaved)} weight(s) not saved, e.g. {unsaved[:3]}")
    return problems


def save_verified(model: Any, out_dir: Path,
                  save: Optional[Callable[[], None]] = None) -> None:
    """``model.save_pretrained(out_dir)``, checked; one retry, then RuntimeError."""
    save = save or (lambda: model.save_pretrained(out_dir))
    for attempt in (1, 2):
        save()
        with Timer() as t:
            try:
                problems = verify_saved(model, out_dir)
            except OSError as e:     # e.g. fsync reporting a failed write
                problems = [f"{type(e).__name__}: {e}"]
        if not problems:
            log.info("checkpoint verified against the in-memory model in %.1fs", t["elapsed"])
            return
        log.warning("checkpoint at %s does not match the model (attempt %d): %s%s", out_dir,
                    attempt, "; ".join(problems[:5]),
                    f" (+{len(problems) - 5} more)" if len(problems) > 5 else "")
    raise RuntimeError(f"checkpoint at {out_dir} still does not match the in-memory model after "
                       f"a second save: {'; '.join(problems[:5])}")


__all__ = ["expected_tensors", "saved_weight_files", "verify_saved", "save_verified"]
