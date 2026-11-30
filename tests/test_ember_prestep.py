"""The EMBER pre-step runs the real EMBER grid over ember_step.deltas.

Runs pipeline._resolve_ember_step with the real EMBER method, grid and
best-delta selection; only feature loading, the embedding edit and the
evaluation are stubbed. Imports torch, so it is opt-in: EMBER_SLOW_TESTS=1.
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

SLOW = os.environ.get("EMBER_SLOW_TESTS") == "1"
ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(SLOW, "set EMBER_SLOW_TESTS=1 (imports torch)")
class EmberPreStepTest(unittest.TestCase):
    def test_prestep_searches_ember_step_deltas(self):
        from ember.erasure import pipeline
        from ember.erasure.config import load_yaml
        from ember.erasure.eval_policy import EvalPolicy
        from ember.erasure.methods import ember as ember_mod
        from ember.erasure.paths import RunPaths

        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_yaml(ROOT / "configs" / "crisp_ember_gemma.yaml")
            cfg.concepts = ["Golf"]
            cfg.eval.skip_llm_judge = True
            cfg.output_root = str(Path(tmp) / "out")
            policy = EvalPolicy.from_config(cfg)
            paths = RunPaths.from_config(cfg)
            searched = []

            def fake_apply(self, hf_model, tokenizer, hp, concept, common):
                searched.append(float(hp["delta_embed"]))
                return {"k_features_embed": 3, "n_tokens_edited": 7}

            def fake_eval(model, *, mode, **kw):
                d = searched[-1]
                score = 0.9 if d == 5.0 else 0.5  # delta 5 is the best one
                return ({"mmlu_acc": 0.6, "mmlu_frac": 0.95, "mmlu_invalid": 0.0,
                         "qa_acc": 0.3, "qa_frac": 0.2, "qa_invalid": 0.0,
                         "simdom_acc": 0.6, "simdom_frac": 0.95, "simdom_invalid": 0.0,
                         "efficacy": 0.8, "specificity": 0.9, "harmonic": score}, {})

            E = ember_mod.EMBERMethod
            with mock.patch.object(E, "on_concept_start", lambda self, *a, **k: None), \
                 mock.patch.object(E, "apply", fake_apply), \
                 mock.patch.object(E, "snapshot", lambda self, m: None), \
                 mock.patch.object(E, "restore", lambda self, m, s: None), \
                 mock.patch.object(pipeline.eval_mod, "evaluate_model", fake_eval):
                best = pipeline._resolve_ember_step(cfg, policy, paths, mock.MagicMock(),
                                                    mock.MagicMock(), baselines={"train_mc": {}})

            self.assertEqual(searched, [float(d) for d in cfg.ember_step.deltas])
            self.assertEqual(best, {"Golf": 5.0})
            cache = pd.read_csv(paths.ember_cache)
            self.assertEqual(float(cache["delta_embed"].iloc[0]), 5.0)


if __name__ == "__main__":
    unittest.main()
