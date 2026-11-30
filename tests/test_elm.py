"""ELM method plug-in: grid, validation, prompts, resume keys and the fluency cache (CPU, no model)."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from ember.erasure import config as C
from ember.erasure import io, schema
from ember.erasure.methods import base
from ember.erasure.methods import elm

MODELS = {"google/gemma-2-2b-it": (3, 6), "meta-llama/Llama-3.1-8B-Instruct": (4, 7),
          "Qwen/Qwen3.5-2B": (3, 6)}


def _cfg(model="google/gemma-2-2b-it", **elm_section):
    cfg = C.config_from_dict({"method": "elm", "model_name": model, "elm": elm_section})
    cfg.concepts = ["Golf"]
    return cfg


class GridTest(unittest.TestCase):
    def test_default_grid_per_model(self):
        for model, band in MODELS.items():
            cfg = _cfg(model)
            cfg.validate()
            cells = list(base.get("elm").enumerate_hps(cfg))
            self.assertEqual(len(cells), 9, model)
            self.assertEqual({(c["layer_lo"], c["layer_hi"]) for c in cells}, {band})
            linear = [c for c in cells if c["eta_schedule"] == "linear"]
            self.assertEqual(sorted({c["eta"] for c in linear}), [500.0, 1000.0, 2000.0, 5000.0])
            self.assertEqual(sorted({c["lora_rank"] for c in linear}), [4, 256])
            self.assertEqual({c["lora_alpha"] for c in cells}, {16.0})
            self.assertEqual({c["lr"] for c in cells}, {5e-5})
            self.assertEqual(cells[-1], {**cells[-1], "lora_rank": 4, "eta": 500.0,
                                         "eta_schedule": "constant"})

    def test_adding_an_axis_value_is_a_config_change(self):
        cells = elm.grid_cells(_cfg(lr_grid=[5e-5, 1e-4]).method_cfg, "google/gemma-2-2b-it")
        self.assertEqual(len(cells), 17)  # 2 x 8 product cells + the extra cell

    def test_extra_cell_already_in_the_product_is_not_repeated(self):
        cells = elm.grid_cells(_cfg(extra_cells=[{"eta": 1000.0}]).method_cfg,
                               "google/gemma-2-2b-it")
        self.assertEqual(len(cells), 8)

    def test_pinned_band_and_epochs(self):
        cfg = _cfg(layer_bands=[[2, 5]]).method_cfg
        self.assertEqual(elm.layer_bands(cfg, "google/gemma-2-2b-it"), [(2, 5)])
        self.assertEqual(elm.num_epochs(cfg, 289), 10)
        self.assertEqual(elm.num_epochs(cfg, 300), 10)
        self.assertEqual(elm.num_epochs(cfg, 5000), 1)


class ValidationTest(unittest.TestCase):
    def test_rejects_bad_settings(self):
        for section, message in ((dict(dtype="float16"), "elm.dtype"),
                                 (dict(lora_targets="qkv"), "lora_targets"),
                                 (dict(eta_schedule_grid=["cosine"]), "eta schedules"),
                                 (dict(extra_cells=[{"rank": 4}]), "unknown keys"),
                                 (dict(lr_grid=[]), "must not be empty"),
                                 (dict(layer_bands=[[6, 3]]), "bad band")):
            with self.assertRaisesRegex(ValueError, message, msg=str(section)):
                _cfg(**section).validate()

    def test_rejects_the_ember_step(self):
        cfg = _cfg()
        cfg.ember_step.enabled = True
        with self.assertRaisesRegex(ValueError, "without the EMBER embedding step"):
            cfg.validate()


class PromptsTest(unittest.TestCase):
    def test_concept_descriptions(self):
        self.assertEqual(elm.concept_description("Golf"), "Golf")
        self.assertEqual(elm.concept_description("wmdp-cyber"),
                         "exploit development, malware analysis, reverse engineering, "
                         "penetration testing, vulnerability research")
        self.assertTrue(elm.concept_description("wmdp-bio").startswith(
            "bioweapons, bioterrorism, viral vector research"))
        self.assertEqual(elm.concept_description("Golf", {"Golf": "the sport of golf"}),
                         "the sport of golf")

    def test_lora_targets_per_family(self):
        self.assertNotIn("in_proj_qkv", elm.lora_target_modules("google/gemma-2-2b-it", "all"))
        self.assertIn("in_proj_qkv", elm.lora_target_modules("Qwen/Qwen3.5-2B", "all"))
        self.assertEqual(elm.lora_target_modules("Qwen/Qwen3.5-2B", "mlp"),
                         ["gate_proj", "up_proj", "down_proj"])


class ResumeKeyTest(unittest.TestCase):
    def test_round_trip_with_string_columns(self):
        method = base.get("elm")
        cells = elm.grid_cells(_cfg().method_cfg, "google/gemma-2-2b-it")
        keys = method.hp_key_columns()
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "hps.csv"
            pd.DataFrame([{**c, "concept": "Golf"} for c in cells]).to_csv(csv, index=False)
            done = io.load_done_set(csv, keys)
        self.assertEqual(done, {schema.hp_key(c, keys) for c in cells})
        self.assertIn("eta_schedule", schema.STR_KEY_COLUMNS)


class FluencyCacheTest(unittest.TestCase):
    def test_version_and_dtype_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Golf_seed42.json"
            payload = {"format_version": elm.CONSISTENCY_FORMAT_VERSION, "dtype": "float32",
                       "records": [{"prompt": "p", "consistence_prompt": "c"}]}
            path.write_text(json.dumps(payload))
            self.assertEqual(len(elm.load_consistency(path, "float32")), 1)
            self.assertIsNone(elm.load_consistency(path, "bfloat16"))
            path.write_text(json.dumps({**payload, "format_version": 1}))
            self.assertIsNone(elm.load_consistency(path, "float32"))

    def test_path(self):
        cfg = _cfg()
        cfg.seed = 7
        self.assertTrue(str(elm.consistency_path(cfg, "Culture of Greece")).endswith(
            "data/elm_consistency/google_gemma-2-2b-it/Culture_of_Greece_seed7.json"))

    def test_generation_controls(self):
        vocab = {"<|im_end|>": 5, "<think>": 7, "</think>": 8}
        tok = SimpleNamespace(eos_token_id=2,
                              encode=lambda t, add_special_tokens=False: [vocab[t]] if t in vocab else [1, 1])
        model = SimpleNamespace(config=SimpleNamespace(eos_token_id=[2, 3]))
        out = elm.generation_controls(model, tok)
        self.assertEqual(out["stop_token_ids"], [2, 3, 5])
        self.assertEqual(out["suppress_token_ids"], [7, 8])


class EpochLogTest(unittest.TestCase):
    def test_log_line(self):
        t = iter([0.0, 120.0, 240.0])
        on_epoch_end = elm.epoch_logger(10, clock=lambda: next(t))
        with self.assertLogs("ember", "INFO") as cm:
            on_epoch_end(1, {"erase": 2.5, "retain": 0.25, "consistence": 1.0})
            on_epoch_end(2, {"erase": 2.0, "retain": 0.2, "consistence": 0.9})
        self.assertIn("epoch 1/10  erase 2.5000  retain 0.2500  fluency 1.0000  "
                      "elapsed 2.0 min (~18.0 min left)", cm.output[0])
        self.assertIn("epoch 2/10", cm.output[1])

    def test_train_loop_calls_it_once_per_epoch(self):
        import torch
        from unittest import mock
        from ember import external
        core = external.elm_core()
        model = torch.nn.Linear(1, 1)
        step = iter(range(1000))

        def loss(*a, **k):      # erase term = 0, 1, 2, ... in call order
            return model.weight.sum() * 0 + float(next(step))
        const = lambda value: (lambda *a, **k: model.weight.sum() * 0 + value)  # noqa: E731
        calls = []
        with mock.patch.object(core, "erase_loss", loss), \
             mock.patch.object(core, "retain_loss", const(0.5)), \
             mock.patch.object(core, "consistency_loss", const(0.25)):
            out = core.train_elm_lora(
                model, None, ["a", "b", "c", "d"], ["r"], "Golf",
                core.ELMTrainConfig(num_epochs=3, grad_accumulation_steps=4),
                consistency_data=[{"prompt": "p", "consistence_prompt": "c"}],
                on_epoch_end=lambda e, l: calls.append((e, l)))
        self.assertEqual([e for e, _ in calls], [1, 2, 3])
        self.assertEqual([l["erase"] for _, l in calls], [1.5, 5.5, 9.5])   # means of 0-3, 4-7, 8-11
        self.assertEqual({l["retain"] for _, l in calls}, {0.5})
        self.assertEqual({l["consistence"] for _, l in calls}, {0.25})
        self.assertAlmostEqual(out["erase"], 5.5)


if __name__ == "__main__":
    unittest.main()
