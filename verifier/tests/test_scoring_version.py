"""The verifier judges by the scoring rule the job's policy names (ekido-core#150), and refuses a rule it does not know."""

import unittest
from unittest import mock

import torch

from ekido_core.canonical import document_hash
from ekido_core.recipes import eval_version_document
from ekido_verifier.evaluate import EvalSet, _predict_text, evaluate_checkpoint

REF = "In amber, this aluminium desk lamp has adjustable arm and is available in size 24 cm."
WRONG = REF.replace("amber", "navy")  # nearly the same words, a different colour


def text_set(scoring=None):
    return EvalSet({}, torch.zeros(1), "e" * 64, recipe_id="product-descriptions", prompts=("p",), references=(REF,), max_prompt_tokens=8, scoring=scoring)


class Model:
    ekido_tokenizer = object()


def run(policy):
    return evaluate_checkpoint(job_id="j", spec={}, policy=policy, eval_set=text_set(), checkpoint_dir=None, reference_dir=None, expected_signer=None, is_final=True)


class JudgedByThePolicysRule(unittest.TestCase):
    def passed(self, scoring):
        with mock.patch("ekido_runtime.llm.generate_answers", return_value=[WRONG]):
            return bool(_predict_text(Model(), text_set(scoring), "cpu").correct[0])

    def test_a_wrong_colour_passes_under_the_first_rule_and_fails_under_the_fact_check(self):
        self.assertTrue(self.passed(1))   # a policy made before the fact check: judged as it was sold
        self.assertFalse(self.passed(2))  # a policy that names the fact check
        self.assertFalse(self.passed(None))  # outside a job: the newest rule

    def test_a_policy_that_names_a_rule_this_core_does_not_know_is_refused_before_anything_is_scored(self):
        policy = {"eval_set_hash": "e" * 64, "eval_version_hash": "0" * 64}
        with self.assertRaises(ValueError) as caught:
            run(policy)
        self.assertIn("scoring rule", str(caught.exception))

    def test_both_known_policies_are_accepted_up_to_the_point_of_loading_a_model(self):
        for version in (1, 2):
            policy = {"eval_set_hash": "e" * 64, "eval_version_hash": document_hash(eval_version_document("product-descriptions", version))}
            with mock.patch("ekido_verifier.evaluate.load_model", side_effect=RuntimeError("reached the model")):
                with self.assertRaises(Exception) as caught:
                    run(policy)
            self.assertNotIn("scoring rule", str(caught.exception), version)


if __name__ == "__main__":
    unittest.main()
