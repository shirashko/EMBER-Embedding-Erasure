"""Relearning must not leak into the next concept of the same job (CPU, tiny model).

Runs pipeline.run on two concepts with relearning on. The method edits the shared model
in place and its restore() undoes only its own edit (as SNMF, PISCES and EMBER do);
relearning is stubbed to change every weight in place, as the real loop does. Each
apply() must start from the original weights. Opt-in (imports torch, transformers):
EMBER_SLOW_TESTS=1.
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.test_pipeline_flow import _fake_mc_eval, _fake_metrics

SLOW = os.environ.get("EMBER_SLOW_TESTS") == "1"
CONCEPTS = ["Golf", "Baseball"]


@unittest.skipUnless(SLOW, "set EMBER_SLOW_TESTS=1 (imports torch)")
class RelearningIsolationTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._td.cleanup()

    def run_pipeline(self, **patches):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from ember.erasure import config as C
        from ember.erasure import pipeline
        from ember.erasure.methods import base

        torch.manual_seed(0)
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=2)).float()
        for p in model.parameters():
            p.requires_grad = False
        model.config.use_cache = True
        initial = {k: v.clone() for k, v in model.state_dict().items()}
        starts = []      # (stage, concept, weights equal the original ones)

        def same_as_initial():
            return all(torch.equal(v, initial[k]) for k, v in model.state_dict().items())

        class InPlaceMethod(base.Method):
            name = "rmu"
            config_class = base.get("rmu").config_class

            def enumerate_hps(self, common):
                yield {"lr": 1.0, "alpha": 1.0, "steering": 1.0, "setting_name": "S"}

            def hp_key_columns(self):
                return ["delta_embed", "lr", "alpha", "steering", "setting_name"]

            def hp_columns(self):
                from ember.erasure import schema
                return schema.EMBED_COLUMNS + schema.RMU_HP_COLUMNS

            def snapshot(self, hf_model):
                return hf_model.get_input_embeddings().weight.detach().clone()

            def restore(self, hf_model, snap):
                with torch.no_grad():
                    hf_model.get_input_embeddings().weight.copy_(snap)

            def apply(self, hf_model, tokenizer, hp, concept, common):
                stage = "final" if self.in_final else "grid/validate"
                starts.append((stage, concept, same_as_initial()))
                with torch.no_grad():
                    hf_model.get_input_embeddings().weight.add_(0.01)
                return {"layer_id": 0, "delta_embed": 0.0, "k_features_embed": 0,
                        "n_tokens_edited": 0}

        method = InPlaceMethod()
        method.in_final = False
        orig_final = pipeline._run_final_test

        def final_test(*a, **k):
            method.in_final = True
            return orig_final(*a, **k)

        def fake_relearning(m, tok, *, relearn_csv_path, **kw):
            m.config.use_cache = False
            with torch.no_grad():
                for p in m.parameters():
                    p.requires_grad = True
                    p.add_(1.0)
            relearn_csv_path.parent.mkdir(parents=True, exist_ok=True)
            relearn_csv_path.write_text("epoch,qa_acc\n1,0.4\n")

        def fake_eval(m, *, baselines, concept_name, mode, eval_alpaca=False,
                      skip_llm_judge=False, **kw):
            metrics = _fake_metrics(mode, False, 0.6, skip_llm_judge)
            records = {}
            if mode.endswith("_mc"):
                records, mc = _fake_mc_eval(mode.split("_")[0], kw.get("eval_mmlu", True))
                metrics.update(mc)
            return metrics, records

        cfg = C.config_from_dict({
            "method": "rmu", "model_name": "google/gemma-2-2b-it", "topk": 1,
            "output_root": str(Path(self._td.name) / "out"),
            "eval": {"skip_llm_judge": True, "alpaca": False},
            "checkpoint": {"enabled": False}, "relearning": {"enabled": True},
        })
        cfg.concepts = list(CONCEPTS)
        cfg.validate()
        with mock.patch.object(pipeline.methods_base, "get", lambda name: method), \
             mock.patch.object(pipeline.model_loader, "load_hf_model",
                               lambda *a, **k: (model, mock.MagicMock())), \
             mock.patch.object(pipeline.eval_mod, "get_baselines", lambda *a, **k: {}), \
             mock.patch.object(pipeline.eval_mod, "evaluate_model", fake_eval), \
             mock.patch.object(pipeline.relearn_mod, "load_relearn_paragraphs",
                               lambda p: {c: ["p1"] for c in CONCEPTS}), \
             mock.patch.object(pipeline.relearn_mod, "run_relearning", fake_relearning), \
             mock.patch.object(pipeline, "_run_final_test", final_test), \
             mock.patch.multiple(pipeline, **patches) if patches else mock.MagicMock():
            pipeline.run(cfg)
        return starts, same_as_initial(), model

    def test_second_concept_starts_from_clean_weights(self):
        starts, clean_at_end, model = self.run_pipeline()
        self.assertEqual([(s, c) for s, c, _ in starts if s == "final"],
                         [("final", "Golf"), ("final", "Baseball")])
        self.assertTrue(all(ok for _, _, ok in starts), starts)
        self.assertTrue(clean_at_end)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        self.assertTrue(model.config.use_cache)

    def test_without_the_restore_the_leak_is_visible(self):
        starts, clean_at_end, _ = self.run_pipeline(_snapshot_weights=lambda m: None)
        final = {c: ok for s, c, ok in starts if s == "final"}
        self.assertEqual(final, {"Golf": True, "Baseball": False})
        self.assertFalse(clean_at_end)


if __name__ == "__main__":
    unittest.main()
