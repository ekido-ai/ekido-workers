"""A final check asked again is answered with the report already signed (the coordinator stopped waiting before it was done).

Without this a check that takes longer than the coordinator's wait is computed again on every asking and never counted.
"""

import json
from pathlib import Path
from unittest import mock

import test_one_verdict as base


class RepeatedFinalCheck(base.OneVerdictPerJob):
    def setUp(self):
        super().setUp()
        self.report = dict(self.payout["reports"][0])
        self.worker._record_final_report(self.report, self.f.spec, self.f.policy)
        self.task = {"task_id": "second-asking", "job_id": self.report["job_id"], "checkpoint_hash": self.report["checkpoint_hash"],
                     "reference_hash": self.report["reference_checkpoint_hash"], "is_final": True, "spec": self.f.spec, "policy": self.f.policy,
                     "manifest": {}, "reference_manifest": None}

    def handle(self, worker, **changed):
        """handle() with the computing part replaced, so a test can tell a resent report from a recomputed one."""
        with mock.patch.object(worker, "_fetch_checkpoint", side_effect=LookupError("computed again")):
            return worker.handle({**self.task, **changed})

    def test_the_same_asking_gets_the_same_signed_report(self):
        self.assertEqual(self.handle(self.worker), self.report)

    def test_the_report_survives_a_restart(self):
        self.assertEqual(self.handle(self.new_worker()), self.report)

    def test_anything_different_is_computed_again(self):
        changes = ({"is_final": False}, {"checkpoint_hash": "f" * 64}, {"job_id": "another-job"}, {"reference_hash": "e" * 64},
                   {"spec": {**self.f.spec, "seed": 12345}}, {"policy": {**self.f.policy, "confidence": 0.5}})
        for change in changes:
            with self.subTest(change=sorted(change)):
                with self.assertRaises(LookupError):
                    self.handle(self.new_worker(), **change)

    def test_a_saved_report_that_was_changed_is_not_sent(self):
        for path in Path(self.directory.name).glob("*.json"):
            saved = json.loads(path.read_text(encoding="utf-8"))
            saved["report"]["verdict"] = "FAIL"  # no longer matches its signature
            path.write_text(json.dumps(saved), encoding="utf-8")
        with self.assertRaises(LookupError):
            self.handle(self.new_worker())


# Only the tests above belong to this file; the inherited ones already run in test_one_verdict.
for name in [n for n in vars(base.OneVerdictPerJob) if n.startswith("test_")]:
    setattr(RepeatedFinalCheck, name, None)
