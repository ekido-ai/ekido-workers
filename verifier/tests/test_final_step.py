"""Only the checkpoint at a job's last step can be judged "final" (workers #12, refund-signing review).

A refund is signed from a quorum of final FAIL reports whose reasons include BELOW_ABSOLUTE_FLOOR or BASE_MODEL_NOT_BEATEN
(`payout_check.check_failed_evidence`). The failure evidence names a checkpoint hash and carries no manifest, and `is_final` comes from
the coordinator's task. So if an early checkpoint could be evaluated as final, it would miss the absolute floor, every honest verifier
would sign that FAIL, and the client would be refunded for a job whose training went on to pass.
"""

import json
import unittest
from pathlib import Path

from ekido_verifier.payout_check import PayoutEvidenceError  # noqa: F401  (the refund check lives in the same module)

import test_evaluate as base

QUALITY_REASONS = {"BELOW_ABSOLUTE_FLOOR", "BASE_MODEL_NOT_BEATEN"}  # the reasons check_failed_evidence accepts as proof of a failed job


class FinalStep(base.Fixture):
    def step(self, checkpoint):
        return json.loads((Path(checkpoint["path"]) / "manifest.json").read_text(encoding="utf-8"))["logical_step"]

    def floor_between_first_and_last(self):
        low = self.evaluate(self.honest[0], None)["metrics"]["accuracy"]
        high = self.evaluate(self.honest[-1], None)["metrics"]["accuracy"]
        self.assertLess(low, high)
        return base.policy(self.eval_set, floor=round((low + high) / 2, 3))

    def test_the_fixture_has_early_checkpoints_and_a_last_one(self):
        self.assertEqual([self.step(c) for c in self.honest], [20, 40, 60])
        self.assertEqual(self.spec["total_logical_steps"], 60)

    def test_an_early_checkpoint_asked_for_as_final_is_not_a_quality_failure(self):
        strict = self.floor_between_first_and_last()
        report = self.evaluate(self.honest[0], None, final=True, pol=strict)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertEqual(report["reasons"], ["NOT_FINAL_STEP"])
        self.assertTrue(QUALITY_REASONS.isdisjoint(report["reasons"]), "an early checkpoint must never count as proof that the job failed its quality bar")

    def test_every_checkpoint_before_the_last_is_refused_as_final_even_with_a_loose_policy(self):
        for checkpoint in self.honest[:-1]:
            with self.subTest(step=self.step(checkpoint)):
                report = self.evaluate(checkpoint, None, final=True)  # floor 0.0: it would otherwise pass
                self.assertEqual((report["verdict"], report["reasons"]), ("FAIL", ["NOT_FINAL_STEP"]))

    def test_the_last_checkpoint_is_still_judged_on_its_merits(self):
        strict = self.floor_between_first_and_last()
        self.assertEqual(self.evaluate(self.honest[-1], None, final=True, pol=strict)["verdict"], "PASS")
        too_strict = base.policy(self.eval_set, floor=0.999)
        failed = self.evaluate(self.honest[-1], None, final=True, pol=too_strict)
        self.assertEqual(failed["reasons"], ["BELOW_ABSOLUTE_FLOOR"])  # a real quality failure at the last step still earns a refund
        self.assertTrue(QUALITY_REASONS.issuperset(failed["reasons"]))

    def test_a_mid_training_check_is_unchanged(self):
        strict = self.floor_between_first_and_last()
        report = self.evaluate(self.honest[0], None, final=False, pol=strict)
        self.assertEqual(report["verdict"], "PASS")  # the floor applies to a final check only
        self.assertFalse(report["is_final"])


if __name__ == "__main__":
    unittest.main()
