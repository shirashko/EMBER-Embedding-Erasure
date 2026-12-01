"""Resume safety: atomic checkpoint saves, ELM adapter cleanup, shared CSVs.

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


def _append_rows(path, worker, n):
    from ember.erasure import io
    for i in range(n):
        io.append_csv_row(Path(path), {"concept": f"c{worker}", "i": i, "relearn": float("nan")},
                          columns=["concept", "i", "relearn"])


def _patch_rows(path, worker, n):
    import pandas as pd
    from ember.erasure import io
    for _ in range(n):
        with io.file_lock(Path(path)):
            df = io.read_csv_safe(Path(path))
            if df.empty:
                continue
            df.loc[df["concept"] == f"c{worker}", "relearn"] = 1.0
            io.write_csv_atomic(df, Path(path))
    assert pd is not None


class SharedCsvTest(unittest.TestCase):
    def test_concurrent_appends_and_patches_lose_nothing(self):
        import multiprocessing as mp
        import pandas as pd
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "final_test_mc.csv"
            ctx = mp.get_context("spawn")
            procs = [ctx.Process(target=_append_rows, args=(str(path), w, 25)) for w in range(8)]
            procs += [ctx.Process(target=_patch_rows, args=(str(path), w, 10)) for w in range(8)]
            for p in procs:
                p.start()
            for p in procs:
                p.join(120)
                self.assertEqual(p.exitcode, 0)
            df = pd.read_csv(path)
            self.assertEqual(len(df), 8 * 25)
            self.assertEqual(sorted(df.groupby("concept").size().tolist()), [25] * 8)
            self.assertFalse((Path(tmp) / "final_test_mc.csv.lock").exists())

    def test_stale_lock_is_removed(self):
        from ember.erasure import io
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.csv"
            lock = Path(tmp) / "x.csv.lock"
            lock.mkdir()
            os.utime(lock, (0, 0))                      # left by a killed process long ago
            with io.file_lock(path, stale_after=60):
                self.assertTrue(lock.is_dir())
            self.assertFalse(lock.exists())
            lock.mkdir()                                # fresh lock held by someone else
            with self.assertRaises(TimeoutError):
                with io.file_lock(path, stale_after=60, timeout=0.5):
                    pass
