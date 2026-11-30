"""Golden-fixture test: every committed run config behaves as recorded.

Compares tests/golden/probe.observe(config) with tests/golden/fixtures/. It
imports the method modules (torch, transformers) but loads no model; about a
couple of minutes on a cold cache.

    python -m unittest tests.test_golden
"""
import json
import unittest

from tests.golden.probe import FIXTURE_DIR, fixture_path, observe, run_config_paths


def _diff(a, b, path="", out=None, limit=20):
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: {'missing in fixture' if k not in a else 'missing now'}")
            else:
                _diff(a[k], b[k], f"{path}/{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            _diff(x, y, f"{path}[{i}]", out, limit)
    elif a != b:
        out.append(f"{path}: fixture={str(a)[:120]!r} now={str(b)[:120]!r}")
    return out


class GoldenTest(unittest.TestCase):
    def test_fixture_set_matches_configs(self):
        wanted = {fixture_path(c).name for c in run_config_paths()}
        have = {f.name for f in FIXTURE_DIR.glob("*.json")}
        self.assertEqual(sorted(have - wanted), [], "fixtures without a config")
        self.assertEqual(sorted(wanted - have), [], "configs without a fixture")

    def test_configs_behave_as_recorded(self):
        failures = {}
        for c in run_config_paths():
            f = fixture_path(c)
            if not f.exists():
                continue
            expected = json.loads(f.read_text(encoding="utf-8"))
            now = json.loads(json.dumps(observe(c), sort_keys=True, ensure_ascii=False))
            d = _diff(expected, now)
            if d:
                failures[c] = d
        msg = "\n".join(f"{c}:\n  " + "\n  ".join(d) for c, d in list(failures.items())[:10])
        self.assertFalse(failures, f"{len(failures)} config(s) changed behaviour:\n{msg}")


if __name__ == "__main__":
    unittest.main()
