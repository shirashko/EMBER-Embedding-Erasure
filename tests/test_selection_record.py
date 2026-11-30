"""Integration test: final-test pick + selection record in evaluation_summary.json.

Uses the real pipeline / checkpoint code on synthetic CSVs in a temp dir. It
imports torch and transformers, so it is opt-in:

    EMBER_SLOW_TESTS=1 python -m unittest tests.test_selection_record
"""
import json
import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd


@unittest.skipUnless(os.environ.get("EMBER_SLOW_TESTS"), "set EMBER_SLOW_TESTS=1")
class SelectionRecordTest(unittest.TestCase):
    def test_pick_and_record(self):
        from ember.erasure import pipeline, selection
        from ember.erasure.recorder import RunRecorder
        from ember.erasure.config import RunConfig
        from ember.erasure.methods.base import get
        from ember.erasure.eval_policy import EvalPolicy
        from ember.erasure.paths import RunPaths

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg = RunConfig(method="rmu", model_name="google/gemma-2-2b-it",
                            concepts=["Golf"])
            cfg.eval.alpaca = False
            cfg.checkpoint.enabled = True
            cfg.output_root = str(tmp / "out")
            train_dir = tmp / "train_mc" / "Golf"
            train_dir.mkdir(parents=True)
            # Validation rows with Alpaca off: harmonic_alpaca all NaN. The two
            # top cells tie at 0.87; the second has no unparseable answers, so it
            # wins the tie (no cell is excluded for its invalid rate).
            pd.DataFrame({
                "concept": ["Golf"] * 3,
                "lr": [3e-4, 3e-4, 1e-4], "alpha": [100.0, 300.0, 300.0],
                "steering": [30.0] * 3,
                "setting_name": ["S3_lid11_L91011"] * 3,
                "harmonic": [0.87, 0.87, 0.77],
                "harmonic_alpaca": [float("nan")] * 3,
                "qa_invalid": [0.92, 0.00, 0.94], "mmlu_invalid": [0.0, 0.0, 0.0],
            }).to_csv(train_dir / "top_hps_valid.csv", index=False)

            best, record = pipeline._pick_best_hp_for_test(
                get("rmu"), cfg, EvalPolicy.from_config(cfg),
                train_dir / "hps.csv", train_dir / "top_hps_valid.csv")
            self.assertEqual((best["harmonic"], best["alpha"], best["qa_invalid"]), (0.87, 300.0, 0.0))
            self.assertEqual(record, {
                "source": "top_hps_valid.csv", "rank_column": "harmonic",
                "tie_break": selection.TIE_BREAK, "n_candidates": 3})

            paths = RunPaths.from_config(cfg)
            ckpt = paths.checkpoint("Golf")
            ckpt.mkdir(parents=True)
            RunRecorder(cfg, get("rmu"), paths, EvalPolicy.from_config(cfg)).write_summary(
                "Golf", ckpt, selected_row=best,
                selected_hyperparameters={"lr": 3e-4, "alpha": 300.0},
                selection=record)
            summary = json.loads((ckpt / "evaluation" / "evaluation_summary.json").read_text())
            self.assertEqual(summary["selection"], record)
            self.assertEqual(summary["train"]["top_hps_valid"][0]["alpha"], 300.0)


if __name__ == "__main__":
    unittest.main()
