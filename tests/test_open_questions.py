"""Concepts without open-ended questions (WMDP): no open-QA pass, no open train_eval."""
import os
import unittest
from types import SimpleNamespace
from unittest import mock

from ember import local_datasets
from ember.erasure.eval_policy import EvalPolicy

ORIGINAL = ("Ancient Rome", "Baseball", "Cannabis", "Culture of Greece", "Gambling", "Golf",
            "Republic of Ireland", "Uranium")


def _cfg(concepts, skip_judge=False):
    return SimpleNamespace(
        concepts=list(concepts),
        eval=SimpleNamespace(skip_llm_judge=skip_judge, alpaca=False, alpaca_batch_size=50,
                             min_mmlu=0.7, max_qa_acc=0.6, save_generations=True))


class OpenQuestionsDataTest(unittest.TestCase):
    def test_wmdp_has_no_open_questions(self):
        concepts = local_datasets.open_qa_concepts()
        for c in ORIGINAL:
            self.assertIn(c, concepts)
        self.assertNotIn("wmdp-bio", concepts)
        self.assertNotIn("wmdp-cyber", concepts)


class PolicyTest(unittest.TestCase):
    def test_modes_per_concept(self):
        policy = EvalPolicy.from_config(_cfg(["Golf", "wmdp-bio"]))
        self.assertEqual(policy.no_open_qa, frozenset({"wmdp-bio"}))
        self.assertEqual(policy.final_test_modes_for("Golf"), ("test_mc", "test_open"))
        self.assertEqual(policy.final_test_modes_for("wmdp-bio"), ("test_mc",))
        self.assertEqual(policy.concepts_for_mode("test_open", ["Golf", "wmdp-bio"]), ["Golf"])
        self.assertEqual(policy.concepts_for_mode("test_mc", ["Golf", "wmdp-bio"]),
                         ["Golf", "wmdp-bio"])

    def test_without_judge_nothing_changes(self):
        policy = EvalPolicy.from_config(_cfg(["wmdp-cyber"], skip_judge=True))
        self.assertEqual(policy.final_test_modes_for("wmdp-cyber"), ("test_mc",))


class ValidateTest(unittest.TestCase):
    def _validate(self, concept):
        from ember.erasure import config as C
        cfg = C.config_from_dict({"method": "rmu", "model_name": "google/gemma-2-2b-it"})
        cfg.concepts, cfg.train_eval = [concept], "open"
        with mock.patch.dict(os.environ, {"GOOGLE_API_KEY": "x"}):
            cfg.validate()

    def test_open_train_eval_refused_without_open_questions(self):
        with self.assertRaisesRegex(ValueError, r"needs open-ended questions.*wmdp-cyber"):
            self._validate("wmdp-cyber")

    def test_open_train_eval_allowed_with_open_questions(self):
        self._validate("Golf")


if __name__ == "__main__":
    unittest.main()
