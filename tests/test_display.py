"""Log and console output show repo paths relative to the repo root."""
import io
import logging
import unittest

from ember import display
from ember.erasure import log


class ShortPathTest(unittest.TestCase):
    def test_inside_repo_is_relative(self):
        p = display.REPO_ROOT / "results" / "elm" / "hps.csv"
        self.assertEqual(display.short_path(p), "results/elm/hps.csv")
        self.assertEqual(display.short_path(str(p)), "results/elm/hps.csv")
        self.assertEqual(display.short_path(display.REPO_ROOT), ".")

    def test_outside_repo_is_unchanged(self):
        self.assertEqual(display.short_path("/some/hf/cache/model"), "/some/hf/cache/model")
        # a sibling directory that only shares the prefix is not inside the repo
        sibling = str(display.REPO_ROOT) + "-other/x.csv"
        self.assertEqual(display.short_path(sibling), sibling)

    def test_non_paths_pass_through(self):
        self.assertEqual(display.shorten_arg(3), 3)
        self.assertEqual(display.shorten_arg("Golf"), "Golf")


class LogFilterTest(unittest.TestCase):
    def test_log_lines_use_relative_paths(self):
        log.configure()
        logger = logging.getLogger("ember")
        handler = logger.handlers[0]
        buf = io.StringIO()
        old_stream = handler.setStream(buf)
        try:
            p = display.REPO_ROOT / "results" / "x" / "hps.csv"
            log.info("method grid -> %s (%d rows)", p, 3)
            log.info("cache at %s", "/elsewhere/cache")
        finally:
            handler.setStream(old_stream)
        out = buf.getvalue()
        self.assertIn("method grid -> results/x/hps.csv (3 rows)", out)
        self.assertNotIn(str(display.REPO_ROOT), out)
        self.assertIn("cache at /elsewhere/cache", out)


if __name__ == "__main__":
    unittest.main()
