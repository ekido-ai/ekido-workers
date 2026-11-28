"""A restarted verifier still refuses a refund for a job it passed (workers #12, follow-up to the one-verdict rule).

Until a verdict is signed there is no verdict record, and the set of checkpoints this verifier passed lives in memory. The saved final
reports are what survives a restart, so the refund check reads them.
"""

import json
from pathlib import Path

import test_one_verdict as base


class RefundAfterRestart(base.OneVerdictPerJob):
    def evaluate_then_restart(self):
        """Record a final PASS and a final FAIL the way the worker does after an evaluation, then start a new worker."""
        passed, failed = dict(self.payout["reports"][0]), dict(self.refund["reports"][0])
        self.assertEqual((passed["verdict"], passed["is_final"], failed["verdict"]), ("PASS", True, "FAIL"))
        self.worker._record_final_report(passed, self.f.spec, self.f.policy)
        self.worker._record_final_report(failed, self.f.spec, self.f.policy)
        return self.new_worker()

    def test_no_refund_after_a_restart_when_a_pass_was_recorded_and_nothing_signed_yet(self):
        restarted = self.evaluate_then_restart()
        self.assertIsNone(self.sign(self.refund, restarted))

    def test_a_saved_pass_report_that_was_changed_still_blocks_the_refund(self):
        restarted = self.evaluate_then_restart()
        for path in Path(self.directory.name).glob("*.json"):
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["report"]["verdict"] == "PASS":
                saved["report"]["verdict"] = "FAIL"  # no longer matches its signature
                path.write_text(json.dumps(saved), encoding="utf-8")
        self.assertIsNone(self.sign(self.refund, restarted))

    def test_a_refund_with_no_recorded_pass_is_still_signed_after_a_restart(self):
        self.worker._record_final_report(dict(self.refund["reports"][0]), self.f.spec, self.f.policy)
        self.assertIsNotNone(self.sign(self.refund, self.new_worker()))


# Only the tests above belong to this file; the inherited ones already run in test_one_verdict.
for name in [n for n in vars(base.OneVerdictPerJob) if n.startswith("test_")]:
    setattr(RefundAfterRestart, name, None)
