"""The checker's part of a generation job: which rows it lets through, and that a hostile file can't stop it."""

import hashlib
import json
import unittest
import urllib.error
from unittest.mock import Mock

from ekido_core import distill_contract
from ekido_verifier import generated_rows
from ekido_verifier.worker import Verifier, judge_generation

SEEDS = [{"text": "mera parcel kahan hai", "label": "order"}]
GOOD = [{"text": "order abhi tak nahi aaya", "label": "order"}, {"text": "delivery kab hogi bhai", "label": "order"}]


def task(rows=GOOD, data=None, **changes):
    text = distill_contract.jsonl_bytes(rows).decode() if data is None else data
    return {"job_id": "gen-1", "fencing_token": 3, "recipe_id": "ticket-sorter-hinglish", "rows_jsonl": text, "seeds_jsonl": distill_contract.jsonl_bytes(SEEDS).decode(),
            "report": {"generated_rows": len(rows), "row_hash": generated_rows.canonical_row_hash(rows)},
            "test_input_sha256": [distill_contract.input_sha256("Held Out Ticket")], **changes}


class Judging(unittest.TestCase):
    def test_good_rows_pass_and_the_hash_is_of_the_exact_bytes(self):
        verdict = judge_generation(task())
        self.assertEqual((verdict["passed"], verdict["reasons"], verdict["rows"]), (True, [], 2))
        self.assertEqual(verdict["rows_sha256"], hashlib.sha256(distill_contract.jsonl_bytes(GOOD)).hexdigest())

    def test_what_is_refused(self):
        cases = {
            "TEST_OVERLAP": task([{"text": "held out  TICKET", "label": "order"}]),
            "SEED_COPY": task([{"text": "Mera parcel kahan hai", "label": "order"}]),
            "BAD_LABEL": task([{"text": "naya sawaal hai yeh", "label": "free money"}]),
            "NO_ROWS": task(data="\n"),
            "BAD_JSON": task(data="{\n"),
            "REPORT_MISMATCH": task(report={"generated_rows": 9}),
            "NOT_CANONICAL": task(data=json.dumps(GOOD[0]) + "\n", report={}),
            "UNREADABLE": task(data="[" * 200_000 + "\n"),
        }
        for reason, work in cases.items():
            with self.subTest(reason):
                verdict = judge_generation(work)
                self.assertFalse(verdict["passed"])
                self.assertIn(reason, verdict["reasons"])


class Polling(unittest.TestCase):
    def setUp(self):
        self.worker = Verifier("http://coordinator.invalid", "0x" + "1" * 64, "cpu", None, poll_seconds=0)
        self.worker.token = "session"

    def test_it_claims_judges_and_answers(self):
        self.worker._call = Mock(side_effect=[task(), {"ok": True}])
        self.assertTrue(self.worker.check_generation())
        method, path, body = self.worker._call.call_args.args
        self.assertEqual((method, path), ("POST", "/verifier/generations"))
        self.assertEqual((body["job_id"], body["fencing_token"], body["passed"], body["reasons"]), ("gen-1", 3, True, []))
        self.assertNotIn("parcel", json.dumps(body))

    def test_customers_final_checks_come_first(self):
        self.worker.handle = Mock(return_value={})
        self.worker._call = Mock(side_effect=[None, {"task_id": "t"}, {}, None, None, StopIteration()])
        with self.assertRaises(StopIteration):
            self.worker.run_forever()
        self.assertEqual([c.args[1] for c in self.worker._call.call_args_list],
                         ["/verifier/verdicts/claim", "/verifier/tasks/claim", "/verifier/evaluations", "/verifier/verdicts/claim", "/verifier/tasks/claim", "/verifier/generations/claim"])

    def test_an_older_coordinator_is_asked_once(self):
        self.worker._call = Mock(side_effect=urllib.error.HTTPError("u", 404, "no such route", {}, None))
        self.assertFalse(self.worker.check_generation())
        self.assertFalse(self.worker.check_generation())
        self.assertEqual(self.worker._call.call_count, 1)
        self.assertEqual(self.worker.token, "session")


if __name__ == "__main__":
    unittest.main()
