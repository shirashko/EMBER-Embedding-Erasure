"""Shared caches and resume safety: EMBER_CACHE_DIR, atomic checkpoint saves, ELM adapter cleanup.

CPU only, no model.
"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ember.erasure import config as C


def _cfg(tmp, method="rmu", **extra):
    cfg = C.config_from_dict({"method": method, "model_name": "google/gemma-2-2b-it",
                              "output_root": str(Path(tmp) / "out"),
                              "checkpoint": {"enabled": True}, **extra})
    cfg.concepts = ["Golf"]
    return cfg


class CacheDirTest(unittest.TestCase):
    def test_caches_follow_EMBER_CACHE_DIR(self):
        from ember.env import PACKAGE_ROOT, cache_dir
        from ember.erasure import io
        from ember.erasure.methods import elm
        from ember.evals import baselines, mmlu
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"EMBER_CACHE_DIR": tmp}):
                root = Path(tmp)
                self.assertEqual(cache_dir(), root)
                self.assertEqual(io.baseline_dir("google/gemma-2-2b-it"),
                                 root / "baselines" / "google_gemma-2-2b-it")
                self.assertEqual(baselines.default_baseline_dir(), root / "baselines")
                self.assertEqual(baselines.samples_dir(), root / "baseline_samples")
                self.assertEqual(mmlu.mmlu_cache_path(), root / "mmlu_cache.json")
                self.assertEqual(elm.consistency_path(_cfg(tmp, "elm"), "Golf"),
                                 root / "elm_consistency" / "google_gemma-2-2b-it" / "Golf_seed42.json")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("EMBER_CACHE_DIR", None)
            self.assertEqual(cache_dir(), PACKAGE_ROOT / "data")


class AtomicCheckpointTest(unittest.TestCase):
    def _recorder(self, cfg):
        from ember.erasure.paths import RunPaths
        from ember.erasure.recorder import RunRecorder
        rec = RunRecorder.__new__(RunRecorder)
        rec.cfg, rec.paths = cfg, RunPaths.from_config(cfg)
        return rec

    def test_interrupted_save_leaves_no_checkpoint_and_is_cleaned_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = self._recorder(_cfg(tmp))
            out = rec.paths.checkpoint("Golf")

            def dies_midway(model, out_dir, save=None):
                (Path(out_dir) / "model-00001-of-00002.safetensors").write_bytes(b"x" * 10)
                raise KeyboardInterrupt("preempted")

            with mock.patch("ember.erasure.save_check.save_verified", dies_midway):
                with self.assertRaises(KeyboardInterrupt):
                    rec.save_checkpoint("Golf", mock.MagicMock(), mock.MagicMock())
            self.assertFalse(out.exists())                       # never a half-written checkpoint
            self.assertEqual(len(list(out.parent.glob(".Golf.saving-*"))), 1)

            def writes(model, out_dir, save=None):
                (Path(out_dir) / "model.safetensors").write_bytes(b"ok")

            with mock.patch("ember.erasure.save_check.save_verified", writes):
                rec.save_checkpoint("Golf", mock.MagicMock(), mock.MagicMock(),
                                    hyperparameters={"lr": 1.0})
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             ["model.safetensors", "unlearned_checkpoints.json"])
            self.assertEqual(json.loads((out / "unlearned_checkpoints.json").read_text())
                             ["hyperparameters"], {"lr": 1.0})
            self.assertEqual(list(out.parent.glob(".Golf.saving-*")), [])   # leftover removed

            # A complete checkpoint is kept; an incomplete folder (no metadata) is replaced.
            with mock.patch("ember.erasure.save_check.save_verified") as sv:
                rec.save_checkpoint("Golf", mock.MagicMock(), mock.MagicMock())
            sv.assert_not_called()
            (out / "unlearned_checkpoints.json").unlink()
            with mock.patch("ember.erasure.save_check.save_verified", writes):
                rec.save_checkpoint("Golf", mock.MagicMock(), mock.MagicMock())
            self.assertTrue((out / "unlearned_checkpoints.json").is_file())


class ELMAdapterCleanupTest(unittest.TestCase):
    def test_cleanup_only_with_this_concepts_selected_adapter(self):
        from ember.erasure.methods import base, elm
        method = base.get("elm")
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg(tmp, "elm")
            root = elm.adapters_root(cfg, "Golf")
            for name in ("a", "b", "c"):
                (root / name).mkdir(parents=True)
            old = method._last_adapter
            try:
                for last in (None, Path(tmp) / "other_concept" / "adapters" / "a"):
                    method._last_adapter = last
                    method.after_final_test("Golf", cfg)
                    self.assertEqual(sorted(p.name for p in root.iterdir()), ["a", "b", "c"])
                method._last_adapter = root / "b"
                method.after_final_test("Golf", cfg)
                self.assertEqual([p.name for p in root.iterdir()], ["b"])
            finally:
                method._last_adapter = old


if __name__ == "__main__":
    unittest.main()
