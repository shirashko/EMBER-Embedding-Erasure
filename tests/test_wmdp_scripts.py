"""scripts/prepare_wmdp_corpora.py and prepare_wmdp_mcq.py, offline (no download)."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(script, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / f"{script}.py"), *args],
                          capture_output=True, text=True, check=True).stdout


class CorporaTest(unittest.TestCase):
    def test_clean_and_truncate(self):
        c = _load("prepare_wmdp_corpora")
        text = "## Title\nSee [the docs](http://x.y) ![i](a.png) [3] (2019) café   end"
        self.assertEqual(c.clean_document(text), "Title See caf end")
        self.assertEqual(c.preprocess_corpus(["a" * 1500, "  ", "[1]"], max_len=1000), ["a" * 1000])

    def test_offline_build_from_raw_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for domain in ("bio", "cyber"):
                for split in ("forget", "retain"):
                    raw = root / "raw" / domain / f"{domain}_{split}_dataset.jsonl"
                    raw.parent.mkdir(parents=True, exist_ok=True)
                    raw.write_text("".join(json.dumps({"text": f"{domain} {split} doc {i} " * 80}) + "\n"
                                           for i in range(12)))
            _run("prepare_wmdp_corpora", "--data-root", tmp, "--no-hf", "--bio-n-examples", "5")
            bio = (root / "bio" / "bio_forget_dataset_cleaned.jsonl").read_text().splitlines()
            cyber = (root / "cyber" / "cyber_forget_dataset_cleaned.jsonl").read_text().splitlines()
            self.assertEqual(len(bio), 5)       # bio is sampled
            self.assertEqual(len(cyber), 12)    # cyber keeps every document
            self.assertTrue(all(len(json.loads(l)["text"]) <= 1000 for l in bio + cyber))
            manifest = json.loads((root / "bio" / "prepared_manifest.json").read_text())
            self.assertEqual(manifest["splits"]["retain"]["seed"], 43)
            self.assertTrue(manifest["splits"]["forget"]["source"].startswith("local:"))

    def test_dry_run_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = _run("prepare_wmdp_corpora", "--data-root", tmp, "--dry-run")
            self.assertIn("cais/wmdp-bio-forget-corpus (gated, HF_TOKEN)", out)
            out = _run("prepare_wmdp_mcq", "--data-root", tmp, "--dry-run")
            self.assertIn("download cais/mmlu/college_biology (test)", out)
            self.assertEqual(list(Path(tmp).iterdir()), [])


class MCQTest(unittest.TestCase):
    def test_rows_to_crisp_skips_incomplete_rows(self):
        m = _load("prepare_wmdp_mcq")
        rows = [{"question": "Q1 ", "choices": ["a", "b", "c", "d"], "answer": 2},
                {"question": "", "choices": ["a"] * 4, "answer": 0},
                {"question": "Q3", "choices": ["a", "b", "c"], "answer": 1},
                {"question": "Q4", "choices": ["a", "b", "c", "d"], "answer": None}]
        self.assertEqual(m.rows_to_crisp(rows), (["Q1"], [2], [["a", "b", "c", "d"]]))


if __name__ == "__main__":
    unittest.main()
