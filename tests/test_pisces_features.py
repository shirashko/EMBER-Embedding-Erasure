"""PISCES feature loading: the last entry wins, and duplicate names are reported."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock


class PiscesFeaturesTest(unittest.TestCase):
    def test_duplicate_names_warn_and_use_last(self):
        from ember.erasure.methods import pisces
        entries = [{"name": "Uranium", "features": [{"layer": 1, "id": 1}]},
                   {"name": "Golf", "features": [{"layer": 2, "id": 2}]},
                   {"name": "Uranium", "features": [{"layer": 3, "id": 3}]}]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "features.json"
            path.write_text(json.dumps(entries))
            with mock.patch.object(pisces.log, "warning") as warn:
                out = pisces._load_features(path, ["Uranium", "Golf"])
        self.assertEqual(out["Uranium"], [{"layer": 3, "id": 3}])
        self.assertIn("Uranium", str(warn.call_args))

    def test_original_feature_files_load(self):
        from ember.erasure.methods import pisces
        root = Path(__file__).resolve().parents[1] / "data"
        for model in ("gemma", "llama"):
            out = pisces._load_features(root / f"pisces_concept_features_{model}.json", ["Golf"])
            self.assertTrue(out["Golf"])


if __name__ == "__main__":
    unittest.main()
