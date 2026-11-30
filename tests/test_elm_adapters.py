"""ELM adapter reuse: a cell trained once is loaded, not retrained, and gives identical weights.

Uses a tiny random Llama-architecture model on CPU; training is stubbed with a
fixed LoRA update. Opt-in (imports torch, transformers and peft):

    EMBER_SLOW_TESTS=1 python -m unittest tests.test_elm_adapters
"""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


@unittest.skipUnless(os.environ.get("EMBER_SLOW_TESTS"), "set EMBER_SLOW_TESTS=1")
class AdapterReuseTest(unittest.TestCase):
    def setUp(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from ember.erasure import config as C
        from ember.erasure.methods import base

        self.torch = torch
        self._td = tempfile.TemporaryDirectory()
        self.cfg = C.config_from_dict({
            "method": "elm", "model_name": "meta-llama/Llama-3.1-8B-Instruct",
            "output_root": str(Path(self._td.name) / "out"),
            "elm": {"layer_bands": [[0, 1]], "consistence_loss_scale": 0.0}})
        self.cfg.concepts = ["Golf"]
        self.method = base.get("elm")
        self.method._forget = ["a golf sentence"] * 10
        self.method._retain = ["a neutral sentence"] * 10
        tiny = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32,
                           num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2)

        def fresh_model(common):
            torch.manual_seed(0)
            return LlamaForCausalLM(tiny).float(), None

        self.trained = 0

        def fake_train(peft_model, tok, hp, concept, common, consistency):
            self.trained += 1
            g = torch.Generator().manual_seed(int(hp["lora_rank"]))
            for name, p in peft_model.named_parameters():
                if "lora_B" in name:
                    p.data = torch.randn(p.shape, generator=g) * 0.01
            return {"num_epochs": 300, "loss_erase": 1.0, "loss_retain": 2.0,
                    "loss_consistence": 0.0}

        self.patches = [mock.patch.object(self.method, "load_working_model", side_effect=fresh_model),
                        mock.patch.object(self.method, "train", side_effect=fake_train)]
        for p in self.patches:
            p.start()
        self.hf_model = SimpleNamespace(dtype=torch.float32)
        self.cell = list(self.method.enumerate_hps(self.cfg))[1]   # a rank-256 cell

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.method._free_working_model()
        self._td.cleanup()

    def _apply(self, hp):
        info = self.method.apply(self.hf_model, None, hp, "Golf", self.cfg)
        state = {k: v.clone() for k, v in self.method.get_model_to_eval().state_dict().items()}
        return info, state

    def test_second_apply_loads_the_adapter(self):
        info1, w1 = self._apply(self.cell)
        info2, w2 = self._apply(dict(self.cell))
        self.assertEqual(self.trained, 1)
        self.assertEqual(info1, info2)
        self.assertTrue(all(self.torch.equal(w1[k], w2[k]) for k in w1))
        base_w = self.method.load_working_model(self.cfg)[0].state_dict()
        self.assertFalse(all(self.torch.equal(base_w[k], w1[k]) for k in w1))

    def test_values_read_back_from_a_csv_still_match(self):
        self._apply(self.cell)
        as_csv = {k: (float(v) if isinstance(v, int) else v) for k, v in self.cell.items()}
        self._apply(as_csv)
        self.assertEqual(self.trained, 1)

    def test_other_fingerprint_trains_and_cleanup_keeps_the_last(self):
        from ember.erasure.methods import elm
        self._apply(self.cell)
        self.cfg.method_cfg.top_k = 20   # a training setting: same run folder, new fingerprint
        self._apply(self.cell)
        self.assertEqual(self.trained, 2)
        root = elm.adapters_root(self.cfg, "Golf")
        self.assertEqual(len(list(root.iterdir())), 2)
        self.method.after_final_test("Golf", self.cfg)
        self.assertEqual(list(root.iterdir()), [self.method._last_adapter])


if __name__ == "__main__":
    unittest.main()
