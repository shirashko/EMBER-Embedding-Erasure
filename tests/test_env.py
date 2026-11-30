"""ember.env.check_package_location: warn when ember comes from another checkout."""
import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ember import env


class PackageLocationTest(unittest.TestCase):
    def _run(self, cwd, repo_root=None):
        environ = {k: v for k, v in os.environ.items() if k != "REPO_ROOT"}
        if repo_root is not None:
            environ["REPO_ROOT"] = str(repo_root)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, environ, clear=True), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            ok = env.check_package_location(Path(cwd))
        return ok, out.getvalue(), err.getvalue()

    def test_same_checkout_is_quiet(self):
        ok, out, err = self._run(env.PACKAGE_ROOT / "ember" / "erasure")
        self.assertTrue(ok)
        self.assertIn(str(env.PACKAGE_ROOT / "ember"), out)
        self.assertEqual(err, "")

    def test_other_checkout_warns(self):
        with tempfile.TemporaryDirectory() as other:
            (Path(other) / "ember").mkdir()
            (Path(other) / "ember" / "__init__.py").write_text("")
            ok, _, err = self._run(Path(other) / "ember")
        self.assertFalse(ok)
        self.assertIn("WARNING", err)

    def test_repo_root_env_wins_over_cwd(self):
        with tempfile.TemporaryDirectory() as other:
            ok, _, err = self._run(env.PACKAGE_ROOT, repo_root=other)
        self.assertFalse(ok)
        self.assertIn("WARNING", err)

    def test_outside_any_checkout_only_logs(self):
        with tempfile.TemporaryDirectory() as d:
            ok, out, err = self._run(d)
        self.assertTrue(ok)
        self.assertIn("[ember] package:", out)
        self.assertEqual(err, "")


if __name__ == "__main__":
    unittest.main()
