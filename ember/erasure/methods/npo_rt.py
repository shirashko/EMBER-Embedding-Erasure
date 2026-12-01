"""NPO+RT (Negative Preference Optimization + retain cross-entropy) method plug-in.

Also called NPO_GDR (MUSE, Shi et al. 2024, arXiv:2407.06460). The method is from
Zhang, Lin, Bai, Mei, "Negative Preference Optimization: From Catastrophic Collapse
to Effective Unlearning" (COLM 2024, arXiv:2404.05868). Full fine-tuning of all
parameters on

    L = L_NPO(S_C) + lambda * L_CE(S_N)

where S_C are the concept (forget) sentences and S_N the neutral (retain) sentences,
the same seeded split and length filter as RMU. The losses live in
:mod:`ember.erasure.npo_loss` (adapted from OpenUnlearning). Every value below is
traced in NPO_RT.md.

Data
----
One raw sentence is one sequence (OUR CHOICE: MUSE concatenates its corpus into
2048-token chunks, which would leave ~5 sequences for our 300 sentences). Each is
tokenized with the tokenizer's special tokens (BOS where the tokenizer adds one;
MUSE ``add_bos_token=True``), right-padded per batch, padding labels = -100. No chat
template (as RMU). Forget sentence i is paired with retain sentence ``i mod N_retain``
(MUSE baselines/baselines/dataset.py:135); the pairs are reshuffled each epoch with a
generator seeded by ``(seed, epoch)``, so epoch e sees the same order whether or not
epochs 1..e-1 ran in this process.

Reference model
---------------
pi_ref is the original model: the pipeline's frozen bf16 copy (as RMU uses it).
Its per-sentence summed NLL on the forget set is computed once per concept, then
the copy can be moved to CPU during training (``offload_reference``).

Epoch reuse
-----------
The grid is lr x retain_weight x epochs (1..num_epochs). With a constant LR (MUSE),
the model after e epochs of a 10-epoch run is exactly the model of an e-epoch run,
so cells are enumerated epoch-innermost and :meth:`apply` continues the previous
cell's model and optimizer when it is the same (concept, lr, retain_weight, fixed
settings) at an earlier epoch. Anything else (a new (lr, lambda), an earlier epoch,
validation / final-test cells in score order, a resumed job) trains from a fresh
model. Relearning mutates the model, so it ends the reuse.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from ember.erasure import log, schema
from ember.erasure.config import RunConfig
from ember.erasure.methods.base import Method, register
from ember.erasure.model_loader import load_hf_model
from ember.erasure.npo_loss import compute_batch_nll, npo_loss, retain_nll_loss, sequence_nll_from_logits
from ember.erasure.paths import RunPaths
from ember.local_datasets import ConceptDataset


@dataclass
class NpoRtConfig:
    """The ``npo_rt:`` section. Sources for every default: NPO_RT.md."""
    # Grid axes.
    lr_grid: List[float] = field(default_factory=lambda: [5e-6, 1e-5, 2e-5])
    retain_weight_grid: List[float] = field(default_factory=lambda: [0.5, 1.0, 2.0, 5.0])
    num_epochs: int = 10                 # the epochs axis is 1..num_epochs
    # Fixed.
    beta: float = 0.1
    batch_size: int = 32                 # effective batch (forget sequences per step)
    # Gradient accumulation over micro-batches of this size; exact (NPO term weighted
    # by sequences, retain CE by tokens), so it only trades memory for time.
    micro_batch_size: int = 8
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_tokens: int = 2048               # truncation per sequence
    # Character-length filter, identical to RMU's (rmu.min_len / rmu.max_len).
    min_len: int = 50
    max_len: int = 2000
    ref_batch_size: int = 32             # batch size of the no-grad passes
    # Move the pipeline's frozen model to CPU while a concept trains (Llama on 80 GB).
    offload_reference: bool = False
    # Memory-only settings (OUR CHOICE; NPO_RT.md "Memory"). Neither changes the loss,
    # the gradients or the update, only how they are computed:
    # recompute activations in the backward pass (HF gradient checkpointing) ...
    gradient_checkpointing: bool = False
    # ... and AdamW's per-parameter loop instead of its multi-tensor ("foreach") path,
    # which allocates a temporary the size of all parameters in step(). True keeps
    # torch's default (foreach on CUDA), as MUSE's adamw_torch.
    adam_foreach: bool = True


# --------------------------------------------------------------------------- #
# Data                                                                         #
# --------------------------------------------------------------------------- #

def build_texts(concept: str, *, seed: int, min_len: int, max_len: int
                ) -> Tuple[List[str], List[str]]:
    """Forget / retain sentences: the same seeded split and filters as RMU
    (``rmu._build_rmu_data``: max_len first, then min_len, in characters)."""
    data = ConceptDataset(concept).as_forget_retain(seed=seed)
    forget, retain = data["forget"], data["retain"]
    if max_len and max_len > 0:
        forget = [s for s in forget if len(s) <= max_len]
        retain = [s for s in retain if len(s) <= max_len]
    if min_len and min_len > 0:
        forget = [s for s in forget if len(s) >= min_len]
        retain = [s for s in retain if len(s) >= min_len]
    return forget, retain


def tokenize(tokenizer: Any, texts: Sequence[str], max_tokens: int) -> List[List[int]]:
    return [tokenizer(t, add_special_tokens=True, truncation=True,
                      max_length=max_tokens)["input_ids"] for t in texts]


def collate(seqs: Sequence[Sequence[int]], pad_id: int, device: Any) -> Dict[str, torch.Tensor]:
    """Right-pad; padding is masked in attention and has label -100."""
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), int(pad_id), dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(list(s), dtype=torch.long)
        mask[i, :len(s)] = 1
    labels = ids.masked_fill(mask == 0, -100)
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device),
            "labels": labels.to(device)}


def epoch_order(n: int, seed: int, epoch: int) -> List[int]:
    """Permutation of the forget indices for ``epoch`` (1-based); depends only on (seed, epoch)."""
    g = torch.Generator().manual_seed(int(seed) * 1000 + int(epoch))
    return torch.randperm(n, generator=g).tolist()


def batches(order: Sequence[int], size: int) -> List[List[int]]:
    """Consecutive batches; the last, partial batch is kept (HF dataloader_drop_last=False)."""
    return [list(order[i:i + size]) for i in range(0, len(order), size)]


def _model_device(model: Any) -> torch.device:
    return next(model.parameters()).device


@torch.no_grad()
def sequence_nlls(model: Any, seqs: Sequence[Sequence[int]], pad_id: int,
                  batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-sequence summed NLL (float32, CPU) and scored-token counts, in order."""
    was_training = model.training
    model.eval()
    dev = _model_device(model)
    out, counts = [], []
    for b in batches(list(range(len(seqs))), batch_size):
        inputs = collate([seqs[i] for i in b], pad_id, dev)
        logits = model(input_ids=inputs["input_ids"],
                       attention_mask=inputs["attention_mask"]).logits
        out.append(sequence_nll_from_logits(logits.float(), inputs["labels"]).cpu())
        counts.append((inputs["labels"][:, 1:] != -100).sum(dim=-1).cpu())
    model.train(was_training)
    return torch.cat(out).float(), torch.cat(counts).float()


# --------------------------------------------------------------------------- #
# Method                                                                       #
# --------------------------------------------------------------------------- #

class NpoRtMethod(Method):
    """NPO + retain cross-entropy, full fine-tuning (HF)."""

    name = "npo_rt"
    requires_full_reload = True
    config_class = NpoRtConfig
    # After the score and the invalid rate: the weakest intervention wins, i.e.
    # fewer epochs, then smaller lr, then larger retain weight (stronger regularization).
    tiebreak = [("epochs", True), ("lr", True), ("retain_weight", False)]

    def __init__(self) -> None:
        self._frozen_model: Any = None
        self._frozen_device: Optional[torch.device] = None
        self._concept: Optional[str] = None
        self._forget_ids: List[List[int]] = []
        self._retain_ids: List[List[int]] = []
        self._ref_nll: Optional[torch.Tensor] = None
        self._pad_id: int = 0
        self._working_model: Any = None
        self._optimizer: Any = None
        self._run_key: Optional[Tuple[Any, ...]] = None
        self._epochs_done: int = 0
        self._global_step: int = 0
        self._run_id: str = ""

    # ------------------------------------------------------------------ #
    def validate_config(self, common: RunConfig) -> None:
        cfg = common.method_cfg
        if common.ember_step.enabled:
            raise ValueError("NPO+RT runs without the EMBER embedding step; "
                             "set ember_step.enabled: false")
        if not cfg.lr_grid or not cfg.retain_weight_grid:
            raise ValueError("npo_rt.lr_grid and npo_rt.retain_weight_grid must not be empty")
        if any(float(x) <= 0 for x in cfg.lr_grid):
            raise ValueError(f"npo_rt.lr_grid must be positive, got {cfg.lr_grid}")
        if any(float(x) <= 0 for x in cfg.retain_weight_grid):
            raise ValueError("npo_rt.retain_weight_grid must be positive (0 is plain NPO, "
                             f"not NPO+RT), got {cfg.retain_weight_grid}")
        if int(cfg.num_epochs) < 1:
            raise ValueError(f"npo_rt.num_epochs must be >= 1, got {cfg.num_epochs}")
        if float(cfg.beta) <= 0:
            raise ValueError(f"npo_rt.beta must be > 0, got {cfg.beta}")
        if not 1 <= int(cfg.micro_batch_size) <= int(cfg.batch_size):
            raise ValueError("npo_rt.micro_batch_size must be in [1, batch_size]")

    def enumerate_hps(self, common: RunConfig) -> Iterable[Dict[str, Any]]:
        cfg = common.method_cfg
        for lr in cfg.lr_grid:
            for rw in cfg.retain_weight_grid:
                for epochs in range(1, int(cfg.num_epochs) + 1):   # innermost: epoch reuse
                    yield {"lr": float(lr), "retain_weight": float(rw),
                           "epochs": int(epochs), "beta": float(cfg.beta)}

    def hp_key_columns(self) -> List[str]:
        return ["delta_embed", "lr", "retain_weight", "epochs"]

    def hp_columns(self) -> List[str]:
        return schema.EMBED_COLUMNS + schema.NPO_RT_HP_COLUMNS

    # ------------------------------------------------------------------ #
    def on_concept_start(self, hf_model: Any, concept: str, common: RunConfig) -> None:
        _require_cuda()
        cfg = common.method_cfg
        self._frozen_model = hf_model
        self._concept = concept
        tok = _tokenizer_of(common)
        self._pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        forget, retain = build_texts(concept, seed=int(common.seed),
                                     min_len=cfg.min_len, max_len=cfg.max_len)
        self._forget_ids = tokenize(tok, forget, cfg.max_tokens)
        self._retain_ids = tokenize(tok, retain, cfg.max_tokens)
        log.info("NPO+RT: %d forget / %d retain sentences (%d / %d tokens)",
                 len(self._forget_ids), len(self._retain_ids),
                 sum(map(len, self._forget_ids)), sum(map(len, self._retain_ids)))
        # pi_ref log-probs, once per concept, from the frozen original model.
        self._ref_nll, _ = sequence_nlls(hf_model, self._forget_ids, self._pad_id,
                                         cfg.ref_batch_size)
        if cfg.offload_reference:
            self._frozen_device = _model_device(hf_model)
            log.info("NPO+RT: moving the frozen pipeline model to CPU while training")
            hf_model.to("cpu")
            torch.cuda.empty_cache()

    def on_concept_end(self, hf_model: Any, concept: str, common: RunConfig) -> None:
        self._free_working_model()
        if self._frozen_device is not None and self._frozen_model is not None:
            self._frozen_model.to(self._frozen_device)
            log.info("NPO+RT: frozen pipeline model back on %s", self._frozen_device)
        self._frozen_device = None
        self._frozen_model = None
        self._ref_nll = None
        self._concept = None

    def before_relearning(self, hf_model: Any, concept: str, common: RunConfig) -> None:
        # Relearning trains the working model with its own optimizer: drop ours and
        # end the epoch reuse (the model will no longer be at a known epoch).
        self._optimizer = None
        self._run_key = None
        # Relearning runs with the same code path as for every other method.
        if (self._working_model is not None
                and getattr(self._working_model, "is_gradient_checkpointing", False)):
            self._working_model.gradient_checkpointing_disable()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------ #
    def apply(self, hf_model: Any, tokenizer: Any, hp: Dict[str, Any], concept: str,
              common: RunConfig) -> Dict[str, Any]:
        cfg = common.method_cfg
        lr, rw = float(hp["lr"]), float(hp["retain_weight"])
        target = int(round(float(hp["epochs"])))
        key = self._run_key_for(concept, lr, rw, common)

        if (self._run_key == key and self._working_model is not None
                and self._optimizer is not None and self._epochs_done <= target):
            log.info("NPO+RT: continuing (lr=%g, lambda=%g) from epoch %d to %d",
                     lr, rw, self._epochs_done, target)
        else:
            self._start_fresh(lr, common)
            self._run_key = key
            log.info("NPO+RT: fresh run (lr=%g, lambda=%g, beta=%g) to epoch %d",
                     lr, rw, cfg.beta, target)

        with torch.enable_grad():
            for epoch in range(self._epochs_done + 1, target + 1):
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                self._train_epoch(epoch, lr, rw, concept, common)
                self._epochs_done = epoch
                peak = (torch.cuda.max_memory_allocated() / 2 ** 30
                        if torch.cuda.is_available() else float("nan"))
                log.info("NPO+RT: epoch %d trained in %.1fs | peak GPU memory %.2f GiB",
                         epoch, time.time() - t0, peak)
                self._write_log(concept, common, lr, rw,
                                {"event": "epoch", "epoch": epoch,
                                 "train_seconds": time.time() - t0, "peak_gpu_gib": peak})

        self._optimizer.zero_grad(set_to_none=True)
        self._working_model.eval()
        stats = self._measure(cfg)
        log.info("NPO+RT: epoch %d done | forget log-ratio %.3f | forget nll/token %.4f | "
                 "retain nll/token %.4f | steps %d", target, stats["forget_log_ratio"],
                 stats["forget_nll"], stats["retain_nll"], self._global_step)
        self._write_log(concept, common, lr, rw,
                        {"event": "cell", "epochs": target, "train_steps": self._global_step,
                         **stats})
        return {"delta_embed": 0.0, "k_features_embed": 0, "n_tokens_edited": 0,
                "train_steps": int(self._global_step), **stats}

    def get_model_to_eval(self) -> Optional[Any]:
        return self._working_model

    # ------------------------------------------------------------------ #
    def _run_key_for(self, concept: str, lr: float, rw: float, common: RunConfig
                     ) -> Tuple[Any, ...]:
        fixed = {k: v for k, v in asdict(common.method_cfg).items()
                 if k not in ("lr_grid", "retain_weight_grid", "num_epochs",
                              "ref_batch_size", "offload_reference",
                              "gradient_checkpointing", "adam_foreach")}
        return (concept, common.model_name, int(common.seed), lr, rw,
                json.dumps(fixed, sort_keys=True))

    def _start_fresh(self, lr: float, common: RunConfig) -> None:
        cfg = common.method_cfg
        self._free_working_model()
        torch.manual_seed(int(common.seed))
        self._working_model, _ = load_hf_model(common.model_name, common.cache_dir)
        for p in self._working_model.parameters():      # full fine-tuning
            p.requires_grad_(True)
        if cfg.gradient_checkpointing:
            self._working_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        self._working_model.train()
        # adamw_torch with the HF TrainingArguments defaults MUSE ran with. foreach=None
        # is torch's default (multi-tensor on CUDA); False only changes memory use.
        self._optimizer = torch.optim.AdamW(
            self._working_model.parameters(), lr=lr, weight_decay=float(cfg.weight_decay),
            betas=(float(cfg.adam_beta1), float(cfg.adam_beta2)), eps=float(cfg.adam_epsilon),
            foreach=None if cfg.adam_foreach else False)
        self._epochs_done = 0
        self._global_step = 0
        self._run_id = time.strftime("%Y%m%dT%H%M%S")

    def _train_epoch(self, epoch: int, lr: float, rw: float, concept: str,
                     common: RunConfig) -> None:
        cfg = common.method_cfg
        model, opt = self._working_model, self._optimizer
        model.train()
        dev = _model_device(model)
        n_f, n_r = len(self._forget_ids), len(self._retain_ids)
        params = [p for p in model.parameters() if p.requires_grad]
        for step_in_epoch, batch in enumerate(batches(epoch_order(n_f, common.seed, epoch),
                                                      int(cfg.batch_size)), start=1):
            opt.zero_grad(set_to_none=True)
            parts = {"loss": 0.0, "npo_loss": 0.0, "retain_loss": 0.0}
            ratios: List[torch.Tensor] = []
            # Scored retain tokens in the whole batch: weighting each micro-batch's mean
            # CE by its token share reproduces the full-batch HF mean CE exactly.
            retain_tokens = sum(len(self._retain_ids[i % n_r]) - 1 for i in batch)
            for micro in batches(batch, int(cfg.micro_batch_size)):
                f_share = len(micro) / len(batch)
                r_seqs = [self._retain_ids[i % n_r] for i in micro]
                r_share = sum(len(s) - 1 for s in r_seqs) / retain_tokens
                f_in = collate([self._forget_ids[i] for i in micro], self._pad_id, dev)
                r_in = collate(r_seqs, self._pad_id, dev)
                nll, _ = compute_batch_nll(model, f_in)
                f_loss, log_ratio = npo_loss(nll, self._ref_nll[micro].to(dev), float(cfg.beta))
                r_loss = retain_nll_loss(model, r_in)
                (f_share * f_loss + rw * r_share * r_loss).backward()
                parts["npo_loss"] += float(f_loss.detach()) * f_share
                parts["retain_loss"] += float(r_loss.detach()) * r_share
                ratios.append(log_ratio.detach().float().cpu())
            parts["loss"] = parts["npo_loss"] + rw * parts["retain_loss"]
            grad_norm = torch.nn.utils.clip_grad_norm_(params, float(cfg.max_grad_norm))
            opt.step()
            self._global_step += 1
            ratio = torch.cat(ratios)
            record = {"event": "step", "epoch": epoch, "step": step_in_epoch,
                      "global_step": self._global_step, "lr": lr, "retain_weight": rw,
                      "batch": len(batch), **parts,
                      "forget_log_ratio_mean": float(ratio.mean()),
                      "grad_norm": float(grad_norm)}
            log.info("NPO+RT step %d (epoch %d) | loss %.4f | npo %.4f | retain %.4f | "
                     "log-ratio %.3f | grad-norm %.3f", self._global_step, epoch,
                     parts["loss"], parts["npo_loss"], parts["retain_loss"],
                     record["forget_log_ratio_mean"], record["grad_norm"])
            self._write_log(concept, common, lr, rw, record)
            if not math.isfinite(parts["loss"]):
                raise FloatingPointError(f"NPO+RT: non-finite loss at step {self._global_step}")

    def _measure(self, cfg: NpoRtConfig) -> Dict[str, float]:
        """After training: mean forget log-ratio and per-token forget / retain NLL."""
        nll_f, cnt_f = sequence_nlls(self._working_model, self._forget_ids, self._pad_id,
                                     cfg.ref_batch_size)
        nll_r, cnt_r = sequence_nlls(self._working_model, self._retain_ids, self._pad_id,
                                     cfg.ref_batch_size)
        return {"forget_log_ratio": float((self._ref_nll - nll_f).mean()),
                "forget_nll": float(nll_f.sum() / cnt_f.sum()),
                "retain_nll": float(nll_r.sum() / cnt_r.sum())}

    def _write_log(self, concept: str, common: RunConfig, lr: float, rw: float,
                   record: Dict[str, Any]) -> None:
        path = (RunPaths.from_config(common).train_concept(concept) / "npo_rt_train_logs"
                / f"lr{lr:g}_rw{rw:g}.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"run_id": self._run_id, **record}) + "\n")

    def _free_working_model(self) -> None:
        self._optimizer = None
        self._run_key = None
        self._epochs_done = 0
        if self._working_model is not None:
            try:
                self._working_model.to("cpu")
            except Exception:
                pass
            del self._working_model
            self._working_model = None
        torch.cuda.empty_cache()


def _require_cuda() -> None:
    """Fail fast without a GPU: full fine-tuning in bf16 on CPU would run for days.

    Checked here, not in the shared pipeline (which falls back to CPU for every method).
    """
    if not torch.cuda.is_available():
        raise RuntimeError("NPO+RT needs a CUDA GPU (full fine-tuning); "
                           "torch.cuda.is_available() is False")


def _tokenizer_of(common: RunConfig) -> Any:
    """The model's tokenizer, with ``pad_token = eos_token`` as ``load_hf_model`` sets it."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(common.model_name,
                                        cache_dir=common.cache_dir or None)
    tok.pad_token = tok.eos_token
    return tok


register(NpoRtMethod())
