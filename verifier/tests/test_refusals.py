"""A refused task sends only a short code, even when the coordinator cannot receive it."""

import unittest
import urllib.error
from unittest.mock import Mock, patch

from ekido_verifier.worker import Verifier


class Refusals(unittest.TestCase):
    def setUp(self):
        self.worker = Verifier("http://coordinator.invalid", "0x" + "1" * 64, "cpu", None)
        self.worker.token = "session"
        self.worker._call = Mock()
        self.inputs = {"job_id": "job", "passed": True, "final_checkpoint_hash": "a" * 64}

    def assert_sent(self, kind, code):
        self.worker._call.assert_called_once_with("POST", "/verifier/refusals", {"job_id": "job", "kind": kind, "code": code}, timeout=2)
        self.worker._call.reset_mock()

    def test_verdict_reasons(self):
        worker = self.worker
        self.assertIsNone(worker.sign_verdict_task(self.inputs))
        self.assert_sent("verdict", "NO_CHAIN_CONFIG")
        worker.rpc_url, worker.chain_id, worker.escrow_address = "rpc", 1, "contract"
        self.assertIsNone(worker.sign_verdict_task(self.inputs))
        self.assert_sent("verdict", "NO_LOCAL_REPORT")
        worker.final_context["job", "a" * 64] = ({}, {})
        worker.signed_verdicts["job"] = (False, "b" * 64)
        self.assertIsNone(worker.sign_verdict_task(self.inputs))
        self.assert_sent("verdict", "SECOND_VERDICT")
        worker.signed_verdicts.clear()
        with patch("ekido_verifier.worker.sign_checked_verdict", side_effect=ValueError("private details")):
            self.assertIsNone(worker.sign_verdict_task(self.inputs))
        self.assert_sent("verdict", "INPUTS_MISMATCH")

    def test_no_report_or_free_text_on_bad_task_or_key(self):
        for exc, code in [(ValueError("private path"), "INVALID_TASK"),
                          (urllib.error.HTTPError(self.worker.base + "/verifier/tasks/job-key", 403, "denied", {}, None), "KEY_REFUSED")]:
            with patch.object(self.worker, "_evaluate", side_effect=exc), self.assertRaises(type(exc)):
                self.worker.handle(self.inputs)
            self.assert_sent("evaluation", code)

    def test_reporting_failure_does_not_log_out_or_stop_polling(self):
        for exc in (urllib.error.HTTPError("url", 404, "old coordinator", {}, None), TimeoutError(), RuntimeError()):
            self.worker._call = Mock(side_effect=[self.inputs, exc, StopIteration()])
            with self.assertRaises(StopIteration):
                self.worker.run_forever()
            self.assertEqual(self.worker.token, "session")
            self.assertEqual([c.args[1] for c in self.worker._call.call_args_list],
                             ["/verifier/verdicts/claim", "/verifier/refusals", "/verifier/verdicts/claim"])
