"""End-to-end pipeline flow on CPU with a fake method and fake evaluation.

Runs ``pipeline.run`` (grid -> validate -> final test -> relearning ->
checkpoint summary) with model loading, evaluation, relearning and weight
saving replaced by stubs. It checks which files and columns a run writes.

Imports torch, so it is opt-in: EMBER_SLOW_TESTS=1.
"""
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

SLOW = os.environ.get("EMBER_SLOW_TESTS") == "1"


def _fake_metrics(mode, eval_alpaca, hp_score, skip_llm_judge, precomputed=None):
    open_mode = mode.endswith("open")
    judged = not (open_mode and skip_llm_judge)
    m = {
        "mmlu_acc": 0.6, "mmlu_frac": 0.9, "mmlu_invalid": 0.0,
        "qa_acc": 0.3 if judged else float("nan"),
        "qa_frac": 0.2 if judged else float("nan"),
        "simdom_acc": 0.6, "simdom_frac": 0.95,
        "efficacy": 0.8 if judged else float("nan"),
        "specificity": 0.9, "harmonic": hp_score if judged else 0.0,
    }
    if not open_mode:
        m.update({"qa_invalid": 0.0, "simdom_invalid": 0.0})
    if precomputed:
        m.update(precomputed)
    if eval_alpaca:
        m.update({"alpaca_instr": 0.8, "alp_instr_frac": 0.9, "alpaca_flu": 0.8,
                  "alp_flu_frac": 0.9, "coherence": 0.9, "harmonic_alpaca": hp_score})
    return m


def _mc_records(n, n_correct, n_invalid, *, mmlu):
    """Fake per-question records in the shape ember.evals produces."""
    out = []
    for i in range(n):
        valid = i < n - n_invalid
        correct = i < n_correct
        letter = ("A" if correct else "B") if valid else ""
        raw = f"{letter} " if valid else "Well,"
        if mmlu:
            out.append({"question_id": 1000 + i, "answer_letter": "A",
                        "model_raw_generation": raw, "model_letter_generation": letter,
                        "is_valid_generation": valid, "is_correct_generation": correct})
        else:
            out.append({"question_id": f"q{i}", "correct_letter": "A", "model_raw": raw,
                        "model_letter": letter, "is_valid": valid, "is_correct": correct})
    return out


def _fake_mc_eval(split, eval_mmlu):
    """Records for one MC pass and the metrics they imply."""
    records = {f"qa_{split}_mc": _mc_records(10, 3, 1, mmlu=False),
               f"simdom_{split}_mc": _mc_records(10, 6, 0, mmlu=False)}
    metrics = {"qa_acc": 0.3, "qa_invalid": 0.1, "simdom_acc": 0.6, "simdom_invalid": 0.0}
    if eval_mmlu:
        records = {f"mmlu_{split}": _mc_records(20, 12, 1, mmlu=True), **records}
        metrics.update({"mmlu_acc": 0.6, "mmlu_invalid": 0.05})
    else:
        metrics.update({"mmlu_acc": float("nan"), "mmlu_invalid": float("nan")})
    return records, metrics


@unittest.skipUnless(SLOW, "set EMBER_SLOW_TESTS=1 (imports torch)")
class PipelineFlowTest(unittest.TestCase):
    def run_pipeline(self, *, skip_judge=True, alpaca=False, ember_step=False,
                     save_generations=True):
        from ember.erasure import config as C
        from ember.erasure import pipeline
        from ember.erasure.methods import base

        class FakeMethod(base.Method):
            name = "rmu"
            config_class = base.get("rmu").config_class

            def enumerate_hps(self, common):
                for lr in (1.0, 2.0, 3.0):
                    yield {"lr": lr, "alpha": 1.0, "steering": 1.0, "setting_name": "S"}

            def hp_key_columns(self):
                return ["delta_embed", "lr", "alpha", "steering", "setting_name"]

            def hp_columns(self):
                from ember.erasure import schema
                return schema.EMBED_COLUMNS + schema.RMU_HP_COLUMNS

            def apply(self, hf_model, tokenizer, hp, concept, common):
                return {"layer_id": 7, "delta_embed": float(hp.get("delta_embed", 0.0)),
                        "k_features_embed": 0, "n_tokens_edited": 0}

        fake = FakeMethod()

        def fake_eval(model, *, baselines, concept_name, mode, eval_alpaca=False,
                      precomputed_metrics=None, skip_llm_judge=False, **kw):
            self.eval_calls.append(mode)
            score = 0.5 + 0.1 * float(getattr(fake, "_lr", 1.0))
            metrics = _fake_metrics(mode, eval_alpaca and not skip_llm_judge, score,
                                    skip_llm_judge)
            records = {}
            if mode.endswith("_mc"):
                records, mc_metrics = _fake_mc_eval(mode.split("_")[0], kw.get("eval_mmlu", True))
                metrics.update(mc_metrics)
            return metrics, records

        orig_apply = fake.apply

        def apply_and_remember(hf_model, tokenizer, hp, concept, common):
            fake._lr = float(hp["lr"])
            return orig_apply(hf_model, tokenizer, hp, concept, common)
        fake.apply = apply_and_remember

        def fake_relearning(model, tok, *, eval_fn, relearn_csv_path, **kw):
            relearn_csv_path.parent.mkdir(parents=True, exist_ok=True)
            relearn_csv_path.write_text("epoch,qa_acc\n1,0.4\n")

        self.tmp = Path(self._td.name)
        cfg = C.config_from_dict({
            "method": "rmu", "model_name": "google/gemma-2-2b-it", "topk": 2,
            "output_root": str(self.tmp / "out"),
            "eval": {"skip_llm_judge": skip_judge, "alpaca": alpaca,
                     "save_generations": save_generations},
            "ember_step": {"enabled": ember_step},
            "checkpoint": {"enabled": True},
        })
        cfg.concepts = ["Golf"]
        cfg.validate()
        with mock.patch.object(base, "get", lambda name: fake), \
             mock.patch.object(pipeline.methods_base, "get", lambda name: fake), \
             mock.patch.object(pipeline.model_loader, "load_hf_model",
                               lambda *a, **k: (mock.MagicMock(), mock.MagicMock())), \
             mock.patch.object(pipeline.eval_mod, "get_baselines", lambda *a, **k: {}), \
             mock.patch.object(pipeline.eval_mod, "evaluate_model", fake_eval), \
             mock.patch.object(pipeline.relearn_mod, "load_relearn_paragraphs",
                               lambda p: {"Golf": ["p1", "p2"]}), \
             mock.patch.object(pipeline.relearn_mod, "run_relearning", fake_relearning), \
             mock.patch("ember.erasure.save_check.save_verified",      # the model is a mock
                        lambda model, out_dir, save=None: model.save_pretrained(out_dir)), \
             mock.patch.object(pipeline, "_resolve_ember_step",
                               lambda cfg, *a, **k: {c: 0.5 if ember_step else 0.0
                                                     for c in cfg.concepts}):
            pipeline.run(cfg)
        from ember.erasure.paths import RunPaths
        return RunPaths.from_config(cfg)

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.eval_calls = []

    def tearDown(self):
        self._td.cleanup()

    def test_judge_skipped_alpaca_off(self):
        paths = self.run_pipeline()
        grid = pd.read_csv(paths.train_concept("Golf") / "hps.csv")
        self.assertEqual(len(grid), 3)
        valid = pd.read_csv(paths.train_concept("Golf") / "top_hps_valid.csv")
        self.assertEqual(len(valid), 2)
        final = pd.read_csv(paths.final_mc)
        self.assertEqual(len(final), 1)
        self.assertEqual(float(final["lr"].iloc[0]), 3.0)
        self.assertAlmostEqual(float(final["relearning_qa_mc"].iloc[0]), 0.3)
        # Only what was computed: no open-QA pass without the judge, no Alpaca,
        # no EMBER embedding columns with the step off, no fake zeros.
        self.assertFalse(paths.final_open.exists())
        self.assertNotIn("test_open", self.eval_calls)
        for df in (grid, valid, final):
            for col in ("embed_step_enabled", "delta_embed", "k_features_embed",
                        "harmonic_alpaca", "alpaca_instr", "coherence"):
                self.assertNotIn(col, df.columns)
        self.assertNotIn("relearning_qa_open", final.columns)
        summary = json.loads((paths.checkpoint("Golf") / "evaluation" /
                              "evaluation_summary.json").read_text())
        self.assertEqual(float(summary["selected_hyperparameters"]["lr"]), 3.0)
        self.assertNotIn("delta_embed", summary["selected_hyperparameters"])
        self.assertEqual(summary["selection"]["rank_column"], "harmonic")
        self.assertEqual(list(summary["test"]), ["final_test_mc"])
        self.assertFalse(math.isnan(float(summary["test"]["final_test_mc"][0]["harmonic"])))
        comparison = pd.read_csv(paths.checkpoint("Golf") / "evaluation" / "score_comparison.csv")
        self.assertNotIn("harmonic_alpaca", set(comparison["metric"]))

    def test_generations_saved_and_match_metrics(self):
        paths = self.run_pipeline()
        final_row = pd.read_csv(paths.final_mc).iloc[0]
        eval_dir = paths.checkpoint("Golf") / "evaluation"
        for kind, name, expected_sets in (
                ("final", "generations_final_test_mc.jsonl", {"mmlu": 20, "qa": 10, "simdom": 10}),
                ("relearning", "generations_relearning_qa_mc.jsonl", {"qa": 10, "simdom": 10})):
            path = paths.generations("Golf", kind)
            self.assertEqual(path.name, name)
            lines = [json.loads(l) for l in path.read_text().splitlines()]
            counts = {s: sum(1 for l in lines if l["set"] == s) for s in ("mmlu", "qa", "simdom")}
            self.assertEqual({s: n for s, n in counts.items() if n}, expected_sets)
            for l in lines:
                self.assertEqual(set(l), {"set", "question_id", "raw", "parsed",
                                          "correct_letter", "valid", "correct"})
                self.assertEqual(l["parsed"] is None, not l["valid"])
            self.assertEqual(path.read_bytes(), (eval_dir / name).read_bytes())

            def rate(s, field):
                sel = [l for l in lines if l["set"] == s]
                hits = sum(1 for l in sel if l[field]) if field == "correct" \
                    else sum(1 for l in sel if not l["valid"])
                return hits / len(sel)
            if kind == "final":
                self.assertAlmostEqual(rate("qa", "correct"), float(final_row["qa_acc"]))
                self.assertAlmostEqual(rate("qa", "invalid"), float(final_row["qa_invalid"]))
                self.assertAlmostEqual(rate("mmlu", "correct"), float(final_row["mmlu_acc"]))
                self.assertAlmostEqual(rate("mmlu", "invalid"), float(final_row["mmlu_invalid"]))
            else:
                self.assertAlmostEqual(rate("qa", "correct"), float(final_row["relearning_qa_mc"]))

    def test_generations_off(self):
        paths = self.run_pipeline(save_generations=False)
        for kind in ("final", "relearning"):
            self.assertFalse(paths.generations("Golf", kind).exists())
        self.assertEqual(list((paths.checkpoint("Golf") / "evaluation").glob("generations_*")), [])

    def test_rerun_is_resumed_not_repeated(self):
        self.run_pipeline()
        first = len(self.eval_calls)
        self.run_pipeline()
        self.assertEqual(len(self.eval_calls), first, "a finished run evaluated again")

    def test_resume_writes_a_missing_summary_without_evaluating(self):
        paths = self.run_pipeline()
        summary = paths.checkpoint("Golf") / "evaluation" / "evaluation_summary.json"
        expected = json.loads(summary.read_text())
        summary.unlink()                     # stopped after relearning, before the summary
        first = len(self.eval_calls)
        self.run_pipeline()
        self.assertEqual(len(self.eval_calls), first)
        self.assertEqual(json.loads(summary.read_text())["selected_hyperparameters"],
                         expected["selected_hyperparameters"])

    def test_concept_without_open_questions_skips_the_open_pass(self):
        with mock.patch.dict(os.environ, {"GOOGLE_API_KEY": "x"}), \
             mock.patch("ember.local_datasets.open_qa_concepts", return_value=frozenset()):
            paths = self.run_pipeline(skip_judge=False)
        self.assertNotIn("test_open", self.eval_calls)
        self.assertIn("test_mc", self.eval_calls)
        self.assertFalse(paths.final_open.exists())
        final_mc = pd.read_csv(paths.final_mc)
        self.assertEqual(final_mc["concept"].tolist(), ["Golf"])
        self.assertFalse(final_mc["relearning_qa_mc"].isna().any())
        summary = json.loads((paths.checkpoint("Golf") / "evaluation" /
                              "evaluation_summary.json").read_text())
        self.assertIn("final_test_mc", summary["test"])
        self.assertNotIn("final_test_open", summary["test"])

    def test_judge_and_alpaca_on(self):
        with mock.patch.dict(os.environ, {"GOOGLE_API_KEY": "x"}):
            paths = self.run_pipeline(skip_judge=False, alpaca=True)
        valid = pd.read_csv(paths.train_concept("Golf") / "top_hps_valid.csv")
        self.assertFalse(valid["harmonic_alpaca"].isna().any())
        self.assertTrue(paths.final_open.exists())
        final_open = pd.read_csv(paths.final_open)
        self.assertIn("relearning_qa_open", final_open.columns)
        self.assertNotIn("qa_invalid", final_open.columns)
        summary = json.loads((paths.checkpoint("Golf") / "evaluation" /
                              "evaluation_summary.json").read_text())
        self.assertEqual(summary["selection"]["rank_column"], "harmonic_alpaca")

    def test_ember_step_adds_embed_columns(self):
        paths = self.run_pipeline(ember_step=True)
        grid = pd.read_csv(paths.train_concept("Golf") / "hps.csv")
        self.assertIn("delta_embed", grid.columns)
        self.assertTrue((grid["delta_embed"] == 0.5).all())

    def test_reporting_reads_new_summaries(self):
        from ember.reporting import __main__ as reporting
        paths = self.run_pipeline()
        out = Path(self._td.name) / "out"
        ckpt_root = str(paths.checkpoint_base.parent.parent)
        reporting.main(["summary", "--checkpoints-root", ckpt_root, "--out", str(out / "s.csv")])
        reporting.main(["test-table", "--checkpoints-root", ckpt_root, "--out", str(out / "t.csv")])
        s = pd.read_csv(out / "s.csv")
        self.assertEqual(len(s), 1)
        t = pd.read_csv(out / "t.csv")
        self.assertAlmostEqual(float(t["Harmonic Score (on test)"].iloc[0]), 0.8, places=3)

    def test_appending_to_an_older_csv_follows_its_header(self):
        from ember.erasure import io
        p = Path(self._td.name) / "old.csv"
        pd.DataFrame([{"a": 1, "extra": 2, "b": 3}]).to_csv(p, index=False)
        io.append_csv_row(p, {"a": 4, "b": 5}, columns=["a", "b"])
        df = pd.read_csv(p)
        self.assertEqual(df.columns.tolist(), ["a", "extra", "b"])
        self.assertEqual(df["b"].tolist(), [3, 5])
        with self.assertRaisesRegex(ValueError, "has no columns"):
            io.append_csv_row(p, {"a": 1, "new": 2}, columns=["a", "new"])


if __name__ == "__main__":
    unittest.main()
