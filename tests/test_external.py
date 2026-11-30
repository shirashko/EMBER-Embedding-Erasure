"""ember.external: clear error for a submodule that is not checked out."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ember import external


class ExternalTest(unittest.TestCase):
    def test_missing_submodule_says_how_to_fetch_it(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "CRISP").mkdir()  # empty folder, as after a clone without submodules
            with mock.patch.object(external, "EXTERNAL", Path(d)):
                with self.assertRaisesRegex(ImportError, "git submodule update --init external/CRISP"):
                    external.crisp()

    def test_elm_core_imports(self):
        core = external.elm_core()
        for name in ("train_elm_lora", "ELMTrainConfig", "generate_consistency_data",
                     "positive_prompt_templates", "negative_prompt_templates",
                     "confused_prompt_templates"):
            self.assertTrue(hasattr(core, name), name)
        self.assertEqual(len(core.positive_prompt_templates), 10)
        self.assertEqual(len(core.negative_prompt_templates), 10)
        self.assertEqual(len(core.confused_prompt_templates), 20)

    def test_paths_added_once(self):
        import sys
        with mock.patch.object(sys, "path", list(sys.path)):
            external._add_paths([Path("/x/a"), Path("/x/a")])
            self.assertEqual(sys.path.count("/x/a"), 1)


if __name__ == "__main__":
    unittest.main()
