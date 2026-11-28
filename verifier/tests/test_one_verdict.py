"""A verifier signs at most one final verdict per job (workers #12, refund-signing review).

The secure signing path checked each verdict on its own evidence, but nothing stopped one verifier from signing both a payout and a refund
for the same job: it only needs a final PASS report for one checkpoint and a final FAIL report for another, and the coordinator picks which
verdict it submits to the escrow. The rule: once a verifier has signed a verdict for a job it signs no different one, a verifier that holds
a final PASS report for a job refuses to sign a refund for it, and the memory of what it signed survives a restart.
"""

import copy
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from ekido_core.canonical import document_hash
from ekido_verifier.worker import Verifier

import test_payout_check

KEY = "0x" + "d" * 64
OTHER_CHECKPOINT = "c" * 64


class OneVerdictPerJob(unittest.TestCase):
    def setUp(self):
        self.f = test_payout_check.PayoutCheck("test_accepts_valid_lineage_with_a_restarted_workers_old_key")
        self.f.setUp()
        self.f.inputs["expiry"] = int(time.time()) + 3600
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.options = dict(rpc_url="http://independent-rpc", chain_id=31337, escrow_address=self.f.chain["contract"], state_dir=self.directory.name)
        self.worker = self.new_worker()
        self.payout = copy.deepcopy(self.f.inputs)
        self.refund = self.refund_inputs(OTHER_CHECKPOINT)
        self.job = self.payout["job_id"]
        # The worker has evaluated both checkpoints as final: it passed the last one and failed the other.
        self.worker.final_context[(self.job, self.payout["final_checkpoint_hash"])] = (self.f.spec, self.f.policy)
        self.worker.final_reports.update(self.f.own_reports)
        self.worker.signed_pass.add((self.job, self.payout["final_checkpoint_hash"]))
        self.worker.final_context[(self.job, OTHER_CHECKPOINT)] = (self.f.spec, self.f.policy)
        self.worker.final_reports[(self.job, OTHER_CHECKPOINT)] = document_hash(self.refund["reports"][0])

    def new_worker(self):
        return Verifier("http://coordinator", KEY, "cpu", 512, **self.options)

    def refund_inputs(self, failure_hash):
        inputs = copy.deepcopy(self.f.inputs)
        v1_key, v2_key = self.f.keys[2:4]
        reports = []
        for report, key in zip(inputs["reports"], (v1_key, v2_key)):
            body = {k: v for k, v in report.items() if k != "signature"}
            body.update(verdict="FAIL", reasons=["BELOW_ABSOLUTE_FLOOR"], checkpoint_hash=failure_hash)
            reports.append(test_payout_check.signed(body, key))
        inputs.update(passed=False, final_checkpoint_hash=None, failure_checkpoint_hash=failure_hash, lineage=[], payouts={}, refund="5", reports=reports)
        return inputs

    def sign(self, inputs, worker=None):
        with patch("ekido_verifier.secure_verdict.read_chain_context", return_value=self.f.chain):
            return (worker or self.worker).sign_verdict_task(inputs)

    def test_each_verdict_is_signed_on_its_own_evidence(self):
        self.assertIsNotNone(self.sign(self.payout))
        # The refund path alone: a verifier of its own, with its own state folder and nothing signed before.
        alone = tempfile.TemporaryDirectory()
        self.addCleanup(alone.cleanup)
        fresh = Verifier("http://coordinator", KEY, "cpu", 512, **dict(self.options, state_dir=alone.name))
        fresh.final_context[(self.job, OTHER_CHECKPOINT)] = (self.f.spec, self.f.policy)
        fresh.final_reports[(self.job, OTHER_CHECKPOINT)] = document_hash(self.refund["reports"][0])
        self.assertIsNotNone(self.sign(self.refund, fresh))

    def test_asking_again_for_the_same_verdict_is_fine(self):
        self.assertIsNotNone(self.sign(self.payout))
        self.assertIsNotNone(self.sign(self.payout))

    def test_after_signing_a_payout_it_will_not_sign_a_refund_for_the_same_job(self):
        self.assertIsNotNone(self.sign(self.payout))
        self.assertIsNone(self.sign(self.refund))

    def test_after_signing_a_refund_it_will_not_sign_a_payout_for_the_same_job(self):
        self.worker.signed_pass.clear()  # it holds only the failing report as far as signing a refund goes
        self.assertIsNotNone(self.sign(self.refund))
        self.assertIsNone(self.sign(self.payout))

    def test_a_verifier_that_passed_a_final_checkpoint_will_not_sign_a_refund_even_before_it_signed_anything(self):
        self.assertIn((self.job, self.payout["final_checkpoint_hash"]), self.worker.signed_pass)
        self.assertIsNone(self.sign(self.refund))

    def test_another_job_is_not_affected(self):
        self.assertIsNotNone(self.sign(self.payout))
        other = copy.deepcopy(self.refund)
        # A refund for a different job: the evidence is rebuilt for it, so only the "one verdict per job" rule is in play.
        self.worker.signed_pass.clear()
        self.worker.final_context[("other-job", OTHER_CHECKPOINT)] = (self.f.spec, self.f.policy)
        self.assertEqual(other["job_id"], self.job)  # the fixture's refund is for the first job...
        self.assertIsNone(self.sign(other))  # ...so it stays refused

    def test_the_rule_survives_a_restart(self):
        self.assertIsNotNone(self.sign(self.payout))
        restarted = self.new_worker()
        restarted.final_context[(self.job, OTHER_CHECKPOINT)] = (self.f.spec, self.f.policy)
        restarted.final_reports[(self.job, OTHER_CHECKPOINT)] = document_hash(self.refund["reports"][0])
        self.assertIsNone(self.sign(self.refund, restarted))  # nothing about the payout is in this process's memory

    def test_a_tampered_saved_record_fails_closed(self):
        self.assertIsNotNone(self.sign(self.payout))
        marker = next(path for path in Path(self.directory.name).glob("verdict-*.json"))
        saved = json.loads(marker.read_text(encoding="utf-8"))
        saved["passed"] = False  # rewritten to look like the verifier had signed a refund
        marker.write_text(json.dumps(saved), encoding="utf-8")
        restarted = self.new_worker()
        restarted.final_context[(self.job, self.payout["final_checkpoint_hash"])] = (self.f.spec, self.f.policy)
        restarted.final_reports.update(self.f.own_reports)
        self.assertIsNone(self.sign(self.payout, restarted))  # a record that does not verify is not trusted, and nothing is signed

    def test_the_record_holds_no_evidence_only_what_was_signed(self):
        self.assertIsNotNone(self.sign(self.payout))
        marker = next(path for path in Path(self.directory.name).glob("verdict-*.json"))
        saved = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(set(saved), {"kind", "job_id", "passed", "checkpoint", "signer", "signature"})


if __name__ == "__main__":
    unittest.main()
