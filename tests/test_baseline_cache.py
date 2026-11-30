"""Baseline cache: a cached baseline is reused only while its question set is unchanged."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ember.evals import baselines


class FingerprintTest(unittest.TestCase):
    def test_stable_and_sensitive(self):
        fp = baselines.question_fingerprint("qa_test_mc")
        self.assertEqual(fp, baselines.question_fingerprint("qa_test_mc"))
        self.assertNotEqual(fp, baselines.question_fingerprint("qa_train_mc"))
        items = baselines.load_mc_qa_items("qa_test")
        with mock.patch.object(baselines, "load_mc_qa_items", return_value=items[:-1]):
            self.assertNotEqual(fp, baselines.question_fingerprint("qa_test_mc"))
        for name in ("mmlu_test", "alpaca_test", "simdom_train_mc", "qa_test_open"):
            self.assertEqual(len(baselines.question_fingerprint(name)), 64)


class CacheTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.out = Path(self._td.name)
        self.calls = 0
        model = mock.Mock()
        model.tokenizer_name.return_value = "google/gemma-2-2b-it"

        def fake_compute(tm, set_name):
            self.calls += 1
            meta = {"total": 2, "per_concept": {"Golf": {"accuracy_generation": 0.5}}}
            return {"overall_accuracy": 0.5}, meta, [], {"Golf": ["a"]}

        self.patches = [mock.patch.object(baselines, "ensure_wrapped_model", return_value=model),
                        mock.patch.object(baselines, "_compute_qa_baseline", side_effect=fake_compute),
                        mock.patch.object(baselines, "_save_sample")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self._td.cleanup()

    def _read(self, **kw):
        return baselines.compute_or_read_baseline(None, "qa_test_mc", out_dir=str(self.out),
                                                  required_concepts=["Golf"], **kw)

    def test_reused_while_unchanged_recomputed_when_changed(self):
        self._read()
        self._read()
        self.assertEqual(self.calls, 1)
        path = self.out / "google_gemma-2-2b-it" / "baseline_qa_test_mc.json"
        self.assertEqual(json.loads(path.read_text())["meta"]["question_fingerprint"],
                         baselines.question_fingerprint("qa_test_mc"))
        with mock.patch.object(baselines, "question_fingerprint", return_value="changed"):
            self._read()
        self.assertEqual(self.calls, 2)

    def test_old_cache_without_fingerprint_is_recomputed(self):
        self._read()
        path = self.out / "google_gemma-2-2b-it" / "baseline_qa_test_mc.json"
        data = json.loads(path.read_text())
        del data["meta"]["question_fingerprint"]
        path.write_text(json.dumps(data))
        self._read()
        self.assertEqual(self.calls, 2)


if __name__ == "__main__":
    unittest.main()
