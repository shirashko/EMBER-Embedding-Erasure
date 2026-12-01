"""Every run records the commit it ran from and whether the tree was dirty.

CPU only, no model: reads a throwaway git repo, then runs the pipeline flow harness.
"""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ember import provenance


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


class ReadCodeVersionTest(unittest.TestCase):
    def test_clean_modified_untracked_and_not_a_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _git(repo, "init", "-q")
            (repo / ".gitignore").write_text("outputs/\n")
            (repo / "a.py").write_text("x = 1\n")
            _git(repo, "add", ".")
            _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
            head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, check=True).stdout.strip()

            (repo / "outputs").mkdir()
            (repo / "outputs" / "result.csv").write_text("ignored\n")
            self.assertEqual(provenance.read_code_version(repo),
                             {"commit": head, "dirty": False, "changed_files": []})

            (repo / "a.py").write_text("x = 2\n")
            (repo / "new.py").write_text("y = 1\n")
            v = provenance.read_code_version(repo)
            self.assertEqual(v["commit"], head)
            self.assertTrue(v["dirty"])
            self.assertEqual(sorted(v["changed_files"]), ["a.py", "new.py"])

            plain = Path(tmp) / "plain"
            plain.mkdir()
            self.assertEqual(provenance.read_code_version(plain),
                             {"commit": None, "dirty": None, "changed_files": []})


class RunRecordsCodeVersionTest(unittest.TestCase):
    def test_timing_and_summary_record_it_and_a_dirty_tree_warns(self):
        from tests.test_pipeline_flow import PipelineFlowTest
        dirty = {"commit": "f" * 40, "dirty": True, "changed_files": ["ember/x.py"]}
        flow = PipelineFlowTest("test_judge_skipped_alpaca_off")
        flow.setUp()
        try:
            with mock.patch.object(provenance, "code_version", lambda: dirty), \
                 self.assertLogs("ember", level="WARNING") as logs:
                paths = flow.run_pipeline()
            timing = json.loads((paths.run_root / "timing.json").read_text())
            summary = json.loads((paths.checkpoint("Golf") / "evaluation" /
                                  "evaluation_summary.json").read_text())
        finally:
            flow.tearDown()
        self.assertEqual(timing["code"], dirty)
        self.assertEqual(summary["code"], dirty)
        self.assertTrue(any("uncommitted changes" in line and "ember/x.py" in line
                            for line in logs.output))


if __name__ == "__main__":
    unittest.main()
