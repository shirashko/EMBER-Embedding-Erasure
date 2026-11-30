"""ember.reproduce: the table resolves to one-cell configs; export round-trips."""
import tempfile
import unittest
from pathlib import Path

from ember import reproduce
from ember.erasure.config import load_yaml


class ReproduceTest(unittest.TestCase):
    def test_every_cell_is_a_single_grid_cell(self):
        from ember.erasure.methods.base import get
        for method, model, concept in reproduce.cells():
            cfg = reproduce.resolve(f"{method}/{model}", concept)
            cfg.concepts = [concept]
            cells = list(get(method).enumerate_hps(cfg))
            self.assertEqual(len(cells), 1, (method, model, concept))
            self.assertEqual((cfg.topk, cfg.features_source), (1, "local"))

    def test_export_round_trips(self):
        with tempfile.TemporaryDirectory() as d:
            paths = reproduce.export(Path(d))
            self.assertEqual(len(paths), len(list(reproduce.cells())))
            for method, model, concept in reproduce.cells():
                p = Path(d) / method / model / (concept.lower().replace(" ", "_") + ".yaml")
                self.assertEqual(load_yaml(p).to_dict(),
                                 reproduce.resolve(f"{method}/{model}", concept).to_dict())

    def test_bad_target(self):
        with self.assertRaisesRegex(ValueError, "METHOD/MODEL"):
            reproduce.resolve("snmf", "Golf")
        with self.assertRaisesRegex(ValueError, "No selected cell"):
            reproduce.resolve("snmf/gemma", "Nope")


if __name__ == "__main__":
    unittest.main()
