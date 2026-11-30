"""ELM end to end on CPU: the real pipeline and ELM method, with ELM training stubbed.

pipeline.run (grid -> validate -> final test -> relearning -> checkpoint summary)
on a tiny random Llama-architecture model. Model loading, evaluation, relearning
and ELM's training step are stubbed; LoRA creation, adapter saving and reuse,
merging, the checkpoint and the outputs are real. Opt-in (imports torch, transformers, peft):
EMBER_SLOW_TESTS=1.
"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from tests.test_pipeline_flow import _fake_mc_eval, _fake_metrics

SLOW = os.environ.get("EMBER_SLOW_TESTS") == "1"


@unittest.skipUnless(SLOW, "set EMBER_SLOW_TESTS=1 (imports torch)")
class ELMFlowTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.trained = []
        self.eval_calls = []

    def tearDown(self):
        self._td.cleanup()

    def run_pipeline(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from ember.erasure import config as C
        from ember.erasure import pipeline
        from ember.erasure.methods import base

        tiny = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32,
                           num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2)

        def tiny_model(*a, **k):
            torch.manual_seed(0)
            return LlamaForCausalLM(tiny).float(), mock.MagicMock()

        method = base.get("elm")

        def fake_train(peft_model, tok, hp, concept, common, consistency):
            self.trained.append((hp["lora_rank"], hp["eta"], hp["eta_schedule"]))
            for name, p in peft_model.named_parameters():
                if "lora_B" in name:
                    p.data.fill_(1e-3 * float(hp["eta"]) / 1000.0)
            return {"num_epochs": 10, "loss_erase": 1.0, "loss_retain": 0.5,
                    "loss_consistence": 0.2}

        def fake_eval(model, *, baselines, concept_name, mode, eval_alpaca=False,
                      precomputed_metrics=None, skip_llm_judge=False, **kw):
            self.eval_calls.append(mode)
            # Score depends on the merged weights, so reuse must give the same model.
            w = sum(float(p.detach().abs().sum()) for p in model.parameters())
            metrics = _fake_metrics(mode, False, 0.5 + (w % 1.0) * 0.1, skip_llm_judge)
            records = {}
            if mode.endswith("_mc"):
                records, mc = _fake_mc_eval(mode.split("_")[0], kw.get("eval_mmlu", True))
                metrics.update(mc)
            return metrics, records

        cfg = C.config_from_dict({
            "method": "elm", "model_name": "meta-llama/Llama-3.1-8B-Instruct", "topk": 3,
            "output_root": str(self.tmp / "out"),
            "eval": {"skip_llm_judge": True, "alpaca": False},
            "checkpoint": {"enabled": True},
            "elm": {"layer_bands": [[0, 1]], "consistence_loss_scale": 0.0},
        })
        cfg.concepts = ["Golf"]
        cfg.validate()
        with mock.patch.object(pipeline.model_loader, "load_hf_model", side_effect=tiny_model), \
             mock.patch.object(method, "load_working_model", side_effect=tiny_model), \
             mock.patch.object(method, "train", side_effect=fake_train), \
             mock.patch.object(pipeline.eval_mod, "get_baselines", lambda *a, **k: {}), \
             mock.patch.object(pipeline.eval_mod, "evaluate_model", fake_eval), \
             mock.patch.object(pipeline.relearn_mod, "load_relearn_paragraphs",
                               lambda p: {"Golf": ["p1"]}), \
             mock.patch.object(pipeline.relearn_mod, "run_relearning",
                               lambda m, t, *, relearn_csv_path, **k:
                               relearn_csv_path.write_text("epoch,qa_acc\n1,0.4\n")):
            pipeline.run(cfg)
        from ember.erasure.paths import RunPaths
        return RunPaths.from_config(cfg)

    def test_grid_validate_final_with_adapter_reuse(self):
        from ember.erasure import schema
        paths = self.run_pipeline()
        train = paths.train_concept("Golf")
        grid = pd.read_csv(train / "hps.csv")
        self.assertEqual(len(grid), 9)
        self.assertEqual(len(self.trained), 9)           # validation and final test reuse
        self.assertEqual(len(pd.read_csv(train / "top_hps_valid.csv")), 3)
        self.assertTrue(set(schema.ELM_HP_COLUMNS) <= set(grid.columns))
        self.assertNotIn("delta_embed", grid.columns)    # ELM never uses the EMBER step
        self.assertEqual(set(grid["dtype"]), {"float32"})
        self.assertEqual(set(grid["num_epochs"]), {10})
        final = pd.read_csv(paths.final_mc)
        self.assertEqual(final["concept"].tolist(), ["Golf"])
        self.assertTrue((paths.test_concept("Golf") / "generations_final_test_mc.jsonl").exists())
        summary = json.loads((paths.checkpoint("Golf") / "evaluation" /
                              "evaluation_summary.json").read_text())
        self.assertEqual(summary["method"], "elm")
        self.assertEqual(len(list((train / "adapters").iterdir())), 1)

        # A rerun resumes: nothing is trained or evaluated again.
        n_eval = len(self.eval_calls)
        self.run_pipeline()
        self.assertEqual(len(self.trained), 9)
        self.assertEqual(len(self.eval_calls), n_eval)


if __name__ == "__main__":
    unittest.main()
