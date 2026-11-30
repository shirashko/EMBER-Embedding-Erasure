"""Every erasure manifest row parses and points at a config or table cell that exists."""
import json
import os
import subprocess
import unittest
from pathlib import Path

from ember import reproduce
from ember.models import model_family

ROOT = Path(__file__).resolve().parents[1]
HEADER = "kind\ttarget\tconcept\ttrain_eval\tfeatures_source\targs"


def manifests():
    yield from sorted(ROOT.glob("configs/**/jobs.manifest*.tsv"))


def rows(path):
    lines = [l for l in path.read_text().splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    return lines[0], [l.split("\t") for l in lines[1:]]


class ManifestTest(unittest.TestCase):
    def test_rows_point_at_existing_targets(self):
        cells = {(f"{m}/{model}", c) for m, model, c in reproduce.cells()}
        concepts = {e["concept"] for e in json.loads(
            (ROOT / "data" / "concept_sentences.json").read_text())}
        for path in manifests():
            header, data = rows(path)
            self.assertEqual(header, HEADER, path)
            for r in data:
                self.assertEqual(len(r), 6, (path, r))
                kind, target, concept = r[:3]
                if kind == "config":
                    self.assertTrue((ROOT / target).is_file(), (path, target))
                elif kind == "features":
                    self.assertTrue(model_family(target), (path, target))
                    self.assertIn(concept, concepts, (path, concept))
                else:
                    self.assertEqual(kind, "reproduce", (path, r))
                    self.assertIn((target, concept), cells, path)

    def test_runner_dry_run(self):
        path = ROOT / "configs" / "reproduce" / "jobs.manifest.tsv"
        out = subprocess.run(
            ["bash", str(ROOT / "scripts" / "run_manifest.sh"), "0"],
            env={**os.environ, "DRY_RUN": "1", "MANIFEST": str(path)},
            capture_output=True, text=True, check=True).stdout
        self.assertIn("--reproduce crisp/gemma", out)

    def test_runner_dry_run_features(self):
        path = ROOT / "configs" / "wmdp_configs" / "jobs.manifest.train_mf_features.tsv"
        out = subprocess.run(
            ["bash", str(ROOT / "scripts" / "run_manifest.sh"), "2"],
            env={**os.environ, "DRY_RUN": "1", "MANIFEST": str(path)},
            capture_output=True, text=True, check=True).stdout
        self.assertIn("ember.train_mf_features --concepts wmdp-bio --ranks 200", out)
        self.assertIn("ember.interpret_features --concepts wmdp-bio --tracks mlp --rank 200", out)


if __name__ == "__main__":
    unittest.main()
