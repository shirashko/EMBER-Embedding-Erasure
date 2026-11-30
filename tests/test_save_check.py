"""Checkpoint verification: saved files are re-read and compared with the in-memory model.

Tiny random models on CPU; damage is simulated by zeroing a block of the saved file, the
way a lost NFS write leaves it. Opt-in (imports torch, transformers, peft):
EMBER_SLOW_TESTS=1.
"""
import os
import struct
import tempfile
import unittest
from pathlib import Path

SLOW = os.environ.get("EMBER_SLOW_TESTS") == "1"


def _zero_block(path, size=4096):
    """Zero ``size`` bytes at the start of the tensor data, as an unwritten block reads back."""
    with open(path, "r+b") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        f.seek(8 + header_len)
        f.write(b"\0" * size)


@unittest.skipUnless(SLOW, "set EMBER_SLOW_TESTS=1 (imports torch)")
class SaveCheckTest(unittest.TestCase):
    def setUp(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        self.torch = torch
        self._td = tempfile.TemporaryDirectory()
        self.dir = Path(self._td.name)

        def tiny(tied=False):
            torch.manual_seed(0)
            return LlamaForCausalLM(LlamaConfig(
                vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=2,
                tie_word_embeddings=tied)).to(torch.bfloat16)
        self.tiny = tiny

    def tearDown(self):
        self._td.cleanup()

    def test_exact_match_full_tied_and_sharded(self):
        from ember.erasure.save_check import saved_weight_files, verify_saved
        for label, model, kw in (("full", self.tiny(), {}), ("tied", self.tiny(tied=True), {}),
                                 ("sharded", self.tiny(), {"max_shard_size": "100KB"})):
            out = self.dir / label
            model.save_pretrained(out, **kw)
            self.assertEqual(verify_saved(model, out), [], label)
        self.assertGreater(len(saved_weight_files(self.dir / "sharded", peft=False)), 1)

    def test_zeroed_block_is_reported(self):
        from ember.erasure.save_check import verify_saved
        model = self.tiny()
        model.save_pretrained(self.dir)
        _zero_block(self.dir / "model.safetensors")
        problems = verify_saved(model, self.dir)
        self.assertTrue(problems)
        self.assertRegex(problems[0], r"differs in \d+ of \d+ values \(\d+ of them read back as 0\)")

    def test_changed_model_and_missing_weight_are_reported(self):
        from ember.erasure.save_check import verify_saved
        model = self.tiny()
        model.save_pretrained(self.dir)
        with self.torch.no_grad():
            model.model.layers[0].mlp.down_proj.weight.add_(1.0)
        self.assertIn("down_proj", " ".join(verify_saved(model, self.dir)))
        (self.dir / "model.safetensors").unlink()
        self.assertEqual(verify_saved(model, self.dir), ["missing file(s): ['model.safetensors']"])

    def test_retry_once_then_fail(self):
        from ember.erasure.save_check import save_verified
        model = self.tiny()
        calls = []

        def flaky_save(fail_times):
            def save():
                model.save_pretrained(self.dir)
                calls.append(1)
                if len(calls) <= fail_times:
                    _zero_block(self.dir / "model.safetensors")
            return save

        save_verified(model, self.dir, save=flaky_save(1))      # second save is good
        self.assertEqual(len(calls), 2)
        calls.clear()
        with self.assertRaisesRegex(RuntimeError, "after a second save"):
            save_verified(model, self.dir, save=flaky_save(2))
        self.assertEqual(len(calls), 2)

    def test_peft_adapter(self):
        from peft import LoraConfig, get_peft_model
        from ember.erasure.save_check import save_verified, verify_saved
        model = get_peft_model(self.tiny(), LoraConfig(r=4, target_modules=["down_proj"]))
        with self.torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.normal_()
        save_verified(model, self.dir)
        self.assertTrue((self.dir / "adapter_model.safetensors").is_file())
        _zero_block(self.dir / "adapter_model.safetensors", size=64)
        self.assertTrue(verify_saved(model, self.dir))

    def test_weights_saved_under_the_original_layout_match(self):
        # Real Qwen3.5 is saved under model.language_model.* (save_pretrained reverts the
        # load-time key mapping); the expected tensors go through the same revert.
        from unittest import mock
        from safetensors.torch import save_file
        from ember.erasure import save_check
        model = self.tiny()

        def revert(m, state):
            return {k.replace("model.", "model.language_model.", 1): v for k, v in state.items()}

        def save():
            self.dir.mkdir(exist_ok=True)
            state = revert(model, model.state_dict())
            save_file({k: v.contiguous() for k, v in state.items() if k != "lm_head.weight"
                       or not model.config.tie_word_embeddings}, str(self.dir / "model.safetensors"))

        with mock.patch("transformers.core_model_loading.revert_weight_conversion", revert):
            save_check.save_verified(model, self.dir, save=save)
            self.assertIn("model.language_model.layers.0.mlp.down_proj.weight",
                          save_check.expected_tensors(model))
        # Without the revert, the same files do not match the model's own key names.
        self.assertIn("is not a weight of the model",
                      " ".join(save_check.verify_saved(model, self.dir)))

    def test_recorder_uses_the_check(self):
        from unittest import mock
        from ember.erasure import config as C
        from ember.erasure.recorder import RunRecorder
        cfg = C.config_from_dict({"method": "rmu", "model_name": "google/gemma-2-2b-it",
                                  "output_root": str(self.dir / "out"),
                                  "checkpoint": {"enabled": True}})
        cfg.concepts = ["Golf"]
        rec = RunRecorder.__new__(RunRecorder)
        rec.cfg, rec.paths = cfg, mock.MagicMock()
        rec.paths.checkpoint.return_value = self.dir / "ckpt"
        with mock.patch("ember.erasure.save_check.save_verified") as sv:
            rec.save_checkpoint("Golf", mock.MagicMock(), mock.MagicMock())
        sv.assert_called_once()


if __name__ == "__main__":
    unittest.main()
