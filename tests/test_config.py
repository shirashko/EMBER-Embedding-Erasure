"""Config loading: method-owned sections, strict keys with hints, extends:."""
import tempfile
import textwrap
import unittest
from pathlib import Path

from ember.erasure.config import ConfigError, load_raw, load_yaml


def _write(d: Path, name: str, text: str) -> Path:
    p = d / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text))
    return p


class ConfigLoadingTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_method_section_becomes_method_cfg(self):
        cfg = load_yaml(_write(self.d, "a.yaml", """
            method: crisp
            crisp: {lora_rank: 8}
        """))
        self.assertEqual(cfg.method_cfg.lora_rank, 8)
        self.assertEqual(cfg.to_dict()["crisp"]["lora_rank"], 8)
        self.assertNotIn("rmu", cfg.to_dict())

    def test_other_methods_section_is_rejected(self):
        with self.assertRaisesRegex(ConfigError, "section 'rmu' is for method 'rmu'"):
            load_yaml(_write(self.d, "a.yaml", "method: crisp\nrmu: {batch_size: 2}\n"))

    def test_unknown_keys_get_a_hint(self):
        with self.assertRaisesRegex(ConfigError, r"unknown key 'lora_rnak' \(did you mean 'lora_rank'\?\)"):
            load_yaml(_write(self.d, "a.yaml", "method: crisp\ncrisp: {lora_rnak: 8}\n"))
        with self.assertRaisesRegex(ConfigError, r"did you mean 'feature_selection'"):
            load_yaml(_write(self.d, "a.yaml", "method: snmf\nfeature_selectoin: {}\n"))
        with self.assertRaisesRegex(ConfigError, "unknown key 'skip_judge'"):
            load_yaml(_write(self.d, "a.yaml", "method: snmf\neval: {skip_judge: true}\n"))

    def test_all_errors_reported_together(self):
        with self.assertRaises(ConfigError) as cm:
            load_yaml(_write(self.d, "a.yaml", "method: snmf\nfoo: 1\neval: {bar: 2}\n"))
        self.assertIn("'foo'", str(cm.exception))
        self.assertIn("'bar'", str(cm.exception))

    def test_method_is_required(self):
        with self.assertRaisesRegex(ConfigError, "'method' must be one of"):
            load_yaml(_write(self.d, "a.yaml", "model_name: x\n"))

    def test_extends_merges_nested_and_replaces_lists(self):
        _write(self.d, "base/crisp.yaml", """
            method: crisp
            seed: 1
            crisp: {lora_rank: 4, alpha_grid: [1.0, 2.0]}
            eval: {alpaca: true}
        """)
        cfg = load_yaml(_write(self.d, "variants/down.yaml", """
            extends: ../base/crisp.yaml
            crisp: {lora_targets: down, alpha_grid: [3.0]}
        """))
        self.assertEqual(cfg.seed, 1)
        self.assertEqual(cfg.method_cfg.lora_rank, 4)
        self.assertEqual(cfg.method_cfg.lora_targets, "down")
        self.assertEqual(cfg.method_cfg.alpha_grid, [3.0])
        self.assertTrue(cfg.eval.alpaca)

    def test_extends_list_and_chain(self):
        _write(self.d, "a.yaml", "method: snmf\nseed: 1\nrank: 7\n")
        _write(self.d, "b.yaml", "seed: 2\n")
        _write(self.d, "c.yaml", "extends: [a.yaml, b.yaml]\n")
        raw = load_raw(_write(self.d, "d.yaml", "extends: c.yaml\ntopk: 3\n"))
        self.assertEqual((raw["seed"], raw["rank"], raw["topk"]), (2, 7, 3))
        self.assertNotIn("extends", raw)

    def test_extends_cycle_and_missing_parent(self):
        _write(self.d, "a.yaml", "extends: b.yaml\n")
        _write(self.d, "b.yaml", "extends: a.yaml\n")
        with self.assertRaisesRegex(ConfigError, "cycle"):
            load_raw(self.d / "a.yaml")
        with self.assertRaisesRegex(ConfigError, "not found"):
            load_raw(_write(self.d, "c.yaml", "extends: nope.yaml\n"))


if __name__ == "__main__":
    unittest.main()
