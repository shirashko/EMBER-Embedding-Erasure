"""NPO+RT: loss properties, equivalence with OpenUnlearning, and training-loop exactness.

All on a tiny random Llama in float32 on CPU (no download, no GPU).
"""
from __future__ import annotations

import copy
import math
import tempfile
import unittest
from unittest import mock

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from ember.erasure import npo_loss as L
from ember.erasure import selection


def tiny_model(seed: int = 0):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                      max_position_embeddings=64)
    return LlamaForCausalLM(cfg).float()


def batch(seed: int, n: int = 4, max_len: int = 12):
    """Right-padded batch with labels -100 on padding, varied lengths."""
    from ember.erasure.methods.npo_rt import collate
    g = torch.Generator().manual_seed(seed)
    seqs = [torch.randint(3, 64, (int(torch.randint(4, max_len + 1, (1,), generator=g)),),
                          generator=g).tolist() for _ in range(n)]
    return collate(seqs, pad_id=0, device="cpu")


def perturbed(model, scale: float = 0.05, seed: int = 1):
    other = copy.deepcopy(model)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in other.parameters():
            p.add_(scale * torch.randn(p.shape, generator=g))
    return other


# --------------------------------------------------------------------------- #
# OpenUnlearning reference, copied verbatim for the equivalence test.          #
# MIT License, Copyright (c) 2025 CMU Locus Lab.                               #
# https://github.com/locuslab/open-unlearning @ a69a1d61c0385b1b0b23814be2ca1c7c6d6644b4
#   src/trainer/utils.py:34-67, src/trainer/unlearn/npo.py:12-34 (compute_loss),
#   src/trainer/unlearn/grad_diff.py:25-29 (compute_retain_loss, NLL).               #
# --------------------------------------------------------------------------- #

def ou_compute_batch_nll(model, inputs):
    # get the sum loss for each sequence in a batch
    # NOTE: not same as model(**inputs).loss but has sum loss for each seq in a batch
    outputs = model(**inputs)
    logits = outputs.logits
    labels = inputs["labels"]
    shifted_labels = labels[..., 1:].contiguous()
    logits = logits[..., :-1, :].contiguous()
    loss_function = nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
    loss = loss_function(logits.transpose(-1, -2), shifted_labels).sum(dim=-1)
    return loss, outputs


def ou_compute_dpo_loss(model, ref_model, win_inputs=None, lose_inputs=None, beta=1.0):
    if win_inputs is None and lose_inputs is None:
        raise ValueError("Both win_inputs and lose_inputs can't be None")

    win_log_ratio, lose_log_ratio = 0.0, 0.0
    win_outputs, lose_outputs = None, None

    if win_inputs is not None:
        win_loss, win_outputs = ou_compute_batch_nll(model, win_inputs)
        with torch.no_grad():
            win_ref_loss, _ = ou_compute_batch_nll(ref_model, win_inputs)
        win_log_ratio = -(win_loss - win_ref_loss)

    if lose_inputs is not None:
        lose_loss, lose_outputs = ou_compute_batch_nll(model, lose_inputs)
        with torch.no_grad():
            lose_ref_loss, _ = ou_compute_batch_nll(ref_model, lose_inputs)
        lose_log_ratio = -(lose_loss - lose_ref_loss)

    loss = -2 / beta * F.logsigmoid(beta * (win_log_ratio - lose_log_ratio)).mean()
    return loss, (win_outputs, lose_outputs)


def ou_npo_compute_loss(model, ref_model, inputs, beta, gamma, alpha):
    forget_inputs = inputs["forget"]
    forget_loss, forget_outputs = ou_compute_dpo_loss(
        model=model, ref_model=ref_model, win_inputs=None, lose_inputs=forget_inputs,
        beta=beta)
    retain_inputs = inputs["retain"]
    retain_inputs = {"input_ids": retain_inputs["input_ids"],
                     "attention_mask": retain_inputs["attention_mask"],
                     "labels": retain_inputs["labels"]}
    retain_loss = model(**retain_inputs).loss          # compute_retain_loss, NLL
    return gamma * forget_loss + alpha * retain_loss


# --------------------------------------------------------------------------- #

class NpoLossTest(unittest.TestCase):
    def test_init_loss_is_two_over_beta_log2(self):
        """(a) theta = ref  =>  L_NPO = (2/beta) log 2, for several beta."""
        model, f = tiny_model(), batch(0)
        with torch.no_grad():
            ref_nll, _ = L.compute_batch_nll(model, f)
        for beta in (0.01, 0.1, 1.0, 10.0):
            nll, _ = L.compute_batch_nll(model, f)
            loss, ratio = L.npo_loss(nll, ref_nll, beta)
            self.assertAlmostEqual(float(loss), 2 / beta * math.log(2), places=5)
            self.assertTrue(torch.allclose(ratio, torch.zeros_like(ratio), atol=1e-6))

    def _grads(self, model, loss):
        model.zero_grad(set_to_none=True)
        loss.backward()
        return torch.cat([p.grad.flatten() for p in model.parameters()])

    def test_small_beta_gradient_matches_gradient_ascent(self):
        """(b) beta -> 0: grad L_NPO -> grad L_GA, L_GA = E[log pi(x)] (paper Prop. 1)."""
        model, f = tiny_model(), batch(1)
        ref_model = perturbed(model, scale=0.2)          # theta != ref, so weights != 1
        with torch.no_grad():
            ref_nll, _ = L.compute_batch_nll(ref_model, f)
        nll, _ = L.compute_batch_nll(model, f)
        g_ga = self._grads(model, (-nll).mean())
        errs = []
        for beta in (1.0, 1e-2, 1e-4):
            nll, _ = L.compute_batch_nll(model, f)
            g = self._grads(model, L.npo_loss(nll, ref_nll, beta)[0])
            errs.append(float((g - g_ga).norm() / g_ga.norm()))
        self.assertLess(errs[-1], 1e-3)
        self.assertGreater(errs[0], errs[-1])            # converges as beta shrinks

    def test_gradient_is_adaptively_weighted_ga(self):
        """Eq. (5): grad L_NPO = E[W(x) grad log pi(x)], W = 2 pi^b / (pi^b + pi_ref^b)."""
        model, f, beta = tiny_model(), batch(2), 1.0
        ref_model = perturbed(model, scale=0.2)
        with torch.no_grad():
            ref_nll, _ = L.compute_batch_nll(ref_model, f)
            nll0, _ = L.compute_batch_nll(model, f)
            w = 2 * torch.sigmoid(beta * (ref_nll - nll0))  # = 2 pi^b / (pi^b + pi_ref^b)
        nll, _ = L.compute_batch_nll(model, f)
        g_npo = self._grads(model, L.npo_loss(nll, ref_nll, beta)[0])
        nll, _ = L.compute_batch_nll(model, f)
        g_w = self._grads(model, (w * -nll).mean())
        self.assertTrue(torch.allclose(g_npo, g_w, atol=1e-6, rtol=1e-4))

    def test_toy_run_decreases_loss(self):
        """(c) A few AdamW steps lower the NPO loss and the forget log-ratio; retain stays put."""
        model, f, r = tiny_model(), batch(3, n=8), batch(4, n=8)
        with torch.no_grad():
            ref_nll, _ = L.compute_batch_nll(model, f)
            retain0 = float(model(**r).loss)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
        hist = []
        for _ in range(30):
            out = L.npo_rt_loss(model, f, ref_nll, r, beta=0.1, retain_weight=1.0)
            opt.zero_grad()
            out["loss"].backward()
            opt.step()
            hist.append((float(out["npo_loss"]), float(out["log_ratio"].mean())))
        self.assertLess(hist[-1][0], hist[0][0])
        self.assertLess(hist[-1][1], -1.0)
        with torch.no_grad():
            self.assertLess(float(model(**r).loss), retain0 + 0.5)

    def test_padding_does_not_change_sequence_nll(self):
        model = tiny_model()
        from ember.erasure.methods.npo_rt import collate
        seq = [5, 9, 11, 7, 30]
        alone = collate([seq], 0, "cpu")
        padded = collate([seq, seq + [4] * 6], 0, "cpu")
        with torch.no_grad():
            a, _ = L.compute_batch_nll(model, alone)
            b, _ = L.compute_batch_nll(model, padded)
        self.assertAlmostEqual(float(a[0]), float(b[0]), places=4)


class MemorySettingsTest(unittest.TestCase):
    """The Llama memory-only settings change neither the loss, the gradients nor the update."""

    def test_gradient_checkpointing_gives_same_loss_and_gradients(self):
        f, r = batch(20, n=6), batch(21, n=6)
        ref_nll = L.compute_batch_nll(perturbed(tiny_model(), 0.1), f)[0].detach()
        results = []
        for checkpointing in (False, True):
            model = tiny_model()
            if checkpointing:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
                self.assertTrue(model.is_gradient_checkpointing)
            model.train()
            out = L.npo_rt_loss(model, f, ref_nll, r, beta=0.1, retain_weight=2.0)
            model.zero_grad(set_to_none=True)
            out["loss"].backward()
            results.append((float(out["loss"]), [p.grad.clone() for p in model.parameters()]))
        (l0, g0), (l1, g1) = results
        self.assertAlmostEqual(l0, l1, places=6)
        for a, b in zip(g0, g1):
            self.assertTrue(torch.allclose(a, b, atol=1e-6, rtol=1e-5))

    def test_adamw_foreach_off_gives_same_update(self):
        f, r = batch(22, n=6), batch(23, n=6)
        ref_nll = L.compute_batch_nll(perturbed(tiny_model(), 0.1), f)[0].detach()
        states = []
        for foreach in (None, False):
            model = tiny_model()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0,
                                    foreach=foreach)
            for _ in range(3):
                out = L.npo_rt_loss(model, f, ref_nll, r, beta=0.1, retain_weight=1.0)
                opt.zero_grad(set_to_none=True)
                out["loss"].backward()
                opt.step()
            states.append([p.detach().clone() for p in model.parameters()])
        for a, b in zip(*states):
            self.assertTrue(torch.allclose(a, b, atol=1e-6, rtol=1e-5))


class OpenUnlearningEquivalenceTest(unittest.TestCase):
    """Our NPO+RT loss (precomputed reference NLLs) == OpenUnlearning's NPO.compute_loss
    (reference model run in the step), same batch and model."""

    def test_loss_and_gradients_match(self):
        model = tiny_model()
        ref_model = perturbed(model, scale=0.1)
        f, r = batch(10, n=6), batch(11, n=6)
        for beta, alpha in ((0.1, 1.0), (0.1, 5.0), (1.0, 0.5)):
            ref_nll = __import__("ember.erasure.methods.npo_rt", fromlist=["x"]).sequence_nlls(
                ref_model, [row[m.bool()].tolist() for row, m in
                            zip(f["input_ids"], f["attention_mask"])], 0, 2)[0]
            ours = L.npo_rt_loss(model, f, ref_nll, r, beta=beta, retain_weight=alpha)["loss"]
            model.zero_grad(set_to_none=True)
            ours.backward()
            g_ours = [p.grad.clone() for p in model.parameters()]
            theirs = ou_npo_compute_loss(model, ref_model, {"forget": f, "retain": r},
                                         beta=beta, gamma=1.0, alpha=alpha)
            model.zero_grad(set_to_none=True)
            theirs.backward()
            g_theirs = [p.grad.clone() for p in model.parameters()]
            self.assertAlmostEqual(float(ours), float(theirs), places=5)
            for a, b in zip(g_ours, g_theirs):
                self.assertTrue(torch.allclose(a, b, atol=1e-6, rtol=1e-4))


# --------------------------------------------------------------------------- #
# Training loop: epoch reuse and gradient accumulation are exact.             #
# --------------------------------------------------------------------------- #

class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, text, add_special_tokens=True, truncation=True, max_length=None):
        ids = ([1] if add_special_tokens else []) + [3 + (ord(c) % 60) for c in text]
        return {"input_ids": ids[:max_length] if truncation and max_length else ids}


class TrainingLoopTest(unittest.TestCase):
    def setUp(self):
        from ember.erasure import config as C
        from ember.erasure.methods import base
        self.tmp = tempfile.TemporaryDirectory()
        self.method = base.get("npo_rt")
        self.cfg = C.config_from_dict({
            "method": "npo_rt", "model_name": "google/gemma-2-2b-it", "rank": 100,
            "features_source": "local", "output_root": self.tmp.name,
            "npo_rt": {"lr_grid": [1e-3], "retain_weight_grid": [1.0], "num_epochs": 3,
                       "max_tokens": 12, "batch_size": 64, "micro_batch_size": 64}})
        self.base_state = tiny_model(seed=7).state_dict()

        def load(*_a, **_k):
            m = tiny_model(seed=7)
            m.load_state_dict(self.base_state)
            return m, FakeTokenizer()
        self.patches = [mock.patch("ember.erasure.methods.npo_rt.load_hf_model", load),
                        mock.patch("ember.erasure.methods.npo_rt._tokenizer_of",
                                   lambda _c: FakeTokenizer()),
                        mock.patch("ember.erasure.methods.npo_rt._require_cuda", lambda: None)]
        for p in self.patches:
            p.start()
        self.frozen = load()[0]

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def _state(self):
        return {k: v.clone() for k, v in self.method.get_model_to_eval().state_dict().items()}

    def _apply(self, epochs, **cfg_over):
        for k, v in cfg_over.items():
            setattr(self.cfg.method_cfg, k, v)
        hp = {"lr": 1e-3, "retain_weight": 1.0, "epochs": epochs, "beta": 0.1}
        return self.method.apply(self.frozen, None, hp, "Golf", self.cfg)

    def test_epoch_reuse_equals_fresh_training(self):
        m = self.method
        m.on_concept_start(self.frozen, "Golf", self.cfg)
        info1 = self._apply(1)
        info2 = self._apply(2)                         # continues epoch 1 -> 2
        self.assertEqual(info2["train_steps"], 2 * info1["train_steps"])
        reused = self._state()
        m.on_concept_end(self.frozen, "Golf", self.cfg)

        m.on_concept_start(self.frozen, "Golf", self.cfg)
        fresh_info = self._apply(2)                    # from scratch to epoch 2
        fresh = self._state()
        m.on_concept_end(self.frozen, "Golf", self.cfg)
        self.assertEqual(fresh_info["train_steps"], info2["train_steps"])
        for k in fresh:
            self.assertTrue(torch.allclose(reused[k], fresh[k], atol=1e-6), k)
        self.assertAlmostEqual(info2["forget_log_ratio"], fresh_info["forget_log_ratio"], places=4)
        self.assertLess(info2["forget_log_ratio"], info1["forget_log_ratio"])

    def test_earlier_epoch_retrains(self):
        m = self.method
        m.on_concept_start(self.frozen, "Golf", self.cfg)
        self._apply(2)
        info = self._apply(1)                          # cannot go back: fresh run
        m.on_concept_end(self.frozen, "Golf", self.cfg)
        self.assertEqual(info["train_steps"], 5)       # 300 sentences / 64 -> 5 steps

    def test_gradient_accumulation_is_exact(self):
        m = self.method
        m.on_concept_start(self.frozen, "Golf", self.cfg)
        self._apply(1, micro_batch_size=64)
        full = self._state()
        m.on_concept_end(self.frozen, "Golf", self.cfg)
        m.on_concept_start(self.frozen, "Golf", self.cfg)
        self._apply(1, micro_batch_size=8)
        accum = self._state()
        m.on_concept_end(self.frozen, "Golf", self.cfg)
        for k in full:
            self.assertTrue(torch.allclose(full[k], accum[k], atol=1e-5), k)

    def test_fails_fast_without_cuda(self):
        self.patches[-1].stop()                        # the real check, CUDA reported absent
        try:
            with mock.patch("torch.cuda.is_available", lambda: False):
                with self.assertRaisesRegex(RuntimeError, "needs a CUDA GPU"):
                    self.method.on_concept_start(self.frozen, "Golf", self.cfg)
        finally:
            self.patches[-1].start()
        self.assertIsNone(self.method._ref_nll)        # nothing was computed

    def test_memory_settings_train_the_same_model(self):
        m = self.method
        m.on_concept_start(self.frozen, "Golf", self.cfg)
        self._apply(2)
        default = self._state()
        m.on_concept_end(self.frozen, "Golf", self.cfg)
        m.on_concept_start(self.frozen, "Golf", self.cfg)
        self._apply(2, gradient_checkpointing=True, adam_foreach=False)
        self.assertTrue(m.get_model_to_eval().is_gradient_checkpointing)
        low_mem = self._state()
        m.before_relearning(self.frozen, "Golf", self.cfg)   # relearning: default code path
        self.assertFalse(m.get_model_to_eval().is_gradient_checkpointing)
        m.on_concept_end(self.frozen, "Golf", self.cfg)
        for k in default:
            self.assertTrue(torch.allclose(default[k], low_mem[k], atol=1e-5), k)

    def test_same_data_as_rmu(self):
        from ember.erasure.methods import npo_rt, rmu
        forget, retain = npo_rt.build_texts("Golf", seed=42, min_len=50, max_len=2000)
        rf, rr = rmu._build_rmu_data("Golf", 50, 2000, batch_size=10 ** 9, seed=42)
        self.assertEqual(forget, rf[0][0])
        self.assertEqual(retain, rr[0][0])


class TieBreakTest(unittest.TestCase):
    def test_weakest_intervention_wins_ties(self):
        from ember.erasure.methods import base
        tb = base.get("npo_rt").tiebreak
        df = pd.DataFrame([
            {"harmonic": 0.5, "qa_invalid": 0.0, "mmlu_invalid": 0.0, "epochs": 4, "lr": 1e-5, "retain_weight": 5.0},
            {"harmonic": 0.5, "qa_invalid": 0.0, "mmlu_invalid": 0.0, "epochs": 3, "lr": 2e-5, "retain_weight": 0.5},
            {"harmonic": 0.5, "qa_invalid": 0.0, "mmlu_invalid": 0.0, "epochs": 3, "lr": 1e-5, "retain_weight": 1.0},
            {"harmonic": 0.5, "qa_invalid": 0.0, "mmlu_invalid": 0.0, "epochs": 3, "lr": 1e-5, "retain_weight": 2.0},
            {"harmonic": 0.5, "qa_invalid": 0.1, "mmlu_invalid": 0.0, "epochs": 1, "lr": 5e-6, "retain_weight": 5.0},
            {"harmonic": 0.4, "qa_invalid": 0.0, "mmlu_invalid": 0.0, "epochs": 1, "lr": 5e-6, "retain_weight": 5.0},
        ])
        sel = selection.select(df, primary="harmonic", k=6, tiebreak=tb)
        got = [(r.epochs, r.lr, r.retain_weight) for r in sel.rows.itertuples()]
        self.assertEqual(got[:4], [(3, 1e-5, 2.0), (3, 1e-5, 1.0), (3, 2e-5, 0.5), (4, 1e-5, 5.0)])
        self.assertEqual(got[4], (1, 5e-6, 5.0))         # higher invalid rate loses the tie
        self.assertIn("smaller epochs", sel.describe()["tie_break"])

    def test_default_tiebreak_unchanged(self):
        sel = selection.select(pd.DataFrame([{"harmonic": 0.5, "lr": 1e-4},
                                             {"harmonic": 0.5, "lr": 1e-5}]), primary="harmonic")
        self.assertEqual(float(sel.best["lr"]), 1e-5)
        self.assertEqual(sel.describe()["tie_break"], selection.TIE_BREAK)


if __name__ == "__main__":
    unittest.main()
