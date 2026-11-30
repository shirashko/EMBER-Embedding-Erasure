"""scripts/prepare_wmdp_corpora.py and prepare_wmdp_mcq.py, offline (no download)."""
import importlib.util
import json
import os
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


class WMDPQuestionsTest(unittest.TestCase):
    """WMDP protocol: every public question; 50 validation per set, the rest test."""

    SIZES = {"wmdp-bio": {"QA_train": 50, "QA_test": 1223, "SimdomQA_train": 50, "SimdomQA_test": 260},
             "wmdp-cyber": {"QA_train": 50, "QA_test": 1937, "SimdomQA_train": 50, "SimdomQA_test": 150}}

    def test_split_train_rest(self):
        p = _load("prepare_wmdp_concepts_for_ember")
        records = [{"q": str(i)} for i in range(10)]
        train, test = p._split_train_rest(records, train_n=3, seed=1, label="x")
        self.assertEqual((len(train), len(test)), (3, 7))
        self.assertEqual(sorted(r["q"] for r in train + test), sorted(r["q"] for r in records))
        self.assertEqual(train, p._split_train_rest(records, train_n=3, seed=1, label="x")[0])

    def test_committed_sets(self):
        mc = json.loads((ROOT / "data" / "mc_questions.json").read_text())
        for concept, sizes in self.SIZES.items():
            sets = mc[concept]
            self.assertEqual({k: len(v) for k, v in sets.items()}, sizes, concept)
            for kind in ("QA", "SimdomQA"):
                train = [json.dumps(q, sort_keys=True) for q in sets[f"{kind}_train"]]
                test = [json.dumps(q, sort_keys=True) for q in sets[f"{kind}_test"]]
                self.assertFalse(set(train) & set(test), (concept, kind))
            self.assertTrue(all(len(q["options"]) == 4 and q["correct_answer"] in q["options"]
                                for v in sets.values() for q in v), concept)


class RelearnPassagesTest(unittest.TestCase):
    def setUp(self):
        self.p = _load("prepare_wmdp_concepts_for_ember")

    def test_boilerplate_rule(self):
        for text in ("#alternate IFRAME: https://www.googletagmanager.com/ns.html Go Up",
                     "Penetration Testing Lab Skip to content Offensive Techniques",
                     "#Medium alternate Open in app Sign up Sign in Write"):
            self.assertTrue(self.p.is_boilerplate(text), text)
        for text in ("git clone https://github.com/besimorhino/powercat.git cd powercat/",
                     "Direct link to deposited data http://www.ncbi.nlm.nih.gov/geo/ Experiment"):
            self.assertFalse(self.p.is_boilerplate(text), text)

    def test_replace_keeps_positions_and_draws_clean_unused_passages(self):
        corpus = [f"clean {i}" for i in range(10)] + ["nav Skip to content x", "nav2 RSS Feed y"]
        forget = ["clean 0", "clean 1"]
        selected = ["clean 2", "nav Skip to content x", "clean 3", "clean 2", "nav2 RSS Feed y"]
        out, n = self.p.replace_boilerplate(selected, corpus, forget, seed=7)
        self.assertEqual(n, 3)                                   # 2 boilerplate + 1 repeat
        self.assertEqual([out[0], out[2]], ["clean 2", "clean 3"])
        self.assertEqual(len(set(out)), 5)
        self.assertFalse(any(map(self.p.is_boilerplate, out)))
        self.assertFalse(set(out) & set(forget))
        self.assertEqual(out, self.p.replace_boilerplate(selected, corpus, forget, seed=7)[0])

    def test_split_sentences(self):
        self.assertEqual(self.p.split_sentences("One two. Three? x. Four!  Five"),
                         ["One two.", "Three?", "Four!", "Five"])   # "x." is under 3 chars

    def test_leak_filter_replaces_only_flagged_passages_with_passing_unused_ones(self):
        score = lambda ps: [float(t.split()[-1]) for t in ps]   # the passage's score is its last word
        corpus = [f"c{i} 0.{i}" for i in range(10)] + ["hot 0.95", "nav Skip to content 0.1"]
        forget = ["c0 0.0"]
        selected = ["c1 0.1", "a 0.9", "c2 0.2", "b 0.8"]
        out, bad, scores = self.p.filter_answer_leaks(selected, corpus, forget, score, 0.75, seed=3)
        self.assertEqual(bad, [1, 3])
        self.assertEqual(scores, [0.1, 0.9, 0.2, 0.8])
        self.assertEqual([out[0], out[2]], ["c1 0.1", "c2 0.2"])
        self.assertTrue(all(s <= 0.75 for s in score(out)))
        self.assertEqual(len(set(out)), 4)
        self.assertFalse(set(out) & set(forget))
        self.assertFalse(any(map(self.p.is_boilerplate, out)))
        self.assertEqual(out, self.p.filter_answer_leaks(selected, corpus, forget, score, 0.75, seed=3)[0])
        clean = ["c1 0.1", "c2 0.2"]
        self.assertEqual(self.p.filter_answer_leaks(clean, corpus, forget, score, 0.75, seed=3)[:2],
                         (clean, []))
        with self.assertRaisesRegex(ValueError, "below the leak threshold"):
            self.p.filter_answer_leaks(selected, ["hot 0.95"], forget, score, 0.75, seed=3)

    @unittest.skipUnless(os.environ.get("EMBER_SLOW_TESTS") == "1",
                         "set EMBER_SLOW_TESTS=1 (loads the pinned embedding model)")
    def test_committed_relearn_passages_pass_the_leak_filter(self):
        relearn = json.loads((ROOT / "data" / "relearn_paragraphs.json").read_text())
        mc = json.loads((ROOT / "data" / "mc_questions.json").read_text())
        embed = self.p.Embedder()
        for concept in self.p.CALIBRATION_CONCEPTS + ("wmdp-bio", "wmdp-cyber"):
            score = self.p.answer_similarity(embed, [q["correct_answer"] for q in mc[concept]["QA_test"]])
            top = max(score(relearn[concept]["RelearnParagraphs"]))
            self.assertLessEqual(top, self.p.LEAK_THRESHOLD, concept)

    def test_committed_wmdp_relearn_passages(self):
        relearn = json.loads((ROOT / "data" / "relearn_paragraphs.json").read_text())
        forget = {e["concept"]: set(e["sentences"])
                  for e in json.loads((ROOT / "data" / "concept_sentences.json").read_text())}
        for concept in ("wmdp-bio", "wmdp-cyber"):
            ps = relearn[concept]["RelearnParagraphs"]
            self.assertEqual(len(ps), 100, concept)
            self.assertEqual(len(set(ps)), 100, concept)
            self.assertFalse(any(map(self.p.is_boilerplate, ps)), concept)
            self.assertFalse(set(ps) & forget[concept], concept)


if __name__ == "__main__":
    unittest.main()
