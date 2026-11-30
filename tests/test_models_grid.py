"""ember.models (model families) and ember.erasure.grid (preset axes)."""
import unittest

from ember.erasure import grid
from ember.models import get_spec, model_family


class ModelFamilyTest(unittest.TestCase):
    def test_known_models(self):
        self.assertEqual(model_family("google/gemma-2-2b-it"), "gemma")
        self.assertEqual(model_family("meta-llama/Llama-3.1-8B-Instruct"), "llama")
        self.assertEqual(model_family("outputs/checkpoints/crisp/google_gemma-2-2b-it/Golf"), "gemma")

    def test_unknown_model(self):
        with self.assertRaisesRegex(ValueError, "Unsupported model"):
            model_family("mistralai/Mistral-7B")
        self.assertIsNone(model_family("mistralai/Mistral-7B", strict=False))

    def test_spec_flags(self):
        self.assertTrue(get_spec("google/gemma-2-2b-it").unties_lm_head)
        self.assertTrue(get_spec("google/gemma-2-2b-it").scales_embeddings)
        self.assertFalse(get_spec("meta-llama/Llama-3.1-8B-Instruct").scales_embeddings)


class WrapperFamilyTest(unittest.TestCase):
    """The eval wrapper decides the family through model_family, strictly."""

    def _wrapper(self, name):
        from ember.evals.model_wrap import WrappedHFModel
        w = WrappedHFModel.__new__(WrappedHFModel)
        w.tokenizer = type("Tok", (), {"name_or_path": name})()
        return w

    def test_supported_names(self):
        self.assertTrue(self._wrapper("google/gemma-2-2b-it")._is_gemma())
        self.assertTrue(self._wrapper("meta-llama/Llama-3.1-8B-Instruct")._is_llama())

    def test_unsupported_name_raises(self):
        with self.assertRaisesRegex(ValueError, "Unsupported model"):
            self._wrapper("mistralai/Mistral-7B")._is_gemma()


class GridPinTest(unittest.TestCase):
    ALLOWED = [(0, 8), (9, 17), (13, 25)]

    def test_unset_uses_presets_or_default(self):
        self.assertEqual(grid.pin("a", "m", self.ALLOWED, None), self.ALLOWED)

    def test_pinned_subset_is_normalized(self):
        out = grid.pin("a", "m", self.ALLOWED, [[9, 17]], normalize=lambda r: tuple(r))
        self.assertEqual(out, [(9, 17)])

    def test_value_outside_presets_is_rejected(self):
        with self.assertRaisesRegex(ValueError, r"Invalid SNMF layer_ranges_in \[\(1, 2\)\] for 'm'"):
            grid.pin("SNMF layer_ranges_in", "m", self.ALLOWED, [[1, 2]], normalize=lambda r: tuple(r))


if __name__ == "__main__":
    unittest.main()
