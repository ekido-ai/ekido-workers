"""A verifier signs a verdict only if its expiry is still ahead and no more than a day away (workers #12, refund-signing review).

`expiry` is part of what the verifier signs and it comes from the coordinator's task. The escrow only requires `block.timestamp <= expiry`
and sets no upper bound, so without a limit a coordinator could ask for an expiry years away, collect a quorum-signed payout or refund,
and submit it whenever it suits. The coordinator itself asks for one hour.
"""

import time
import unittest
from unittest.mock import patch

from ekido_verifier.payout_check import MAX_VERDICT_LIFETIME_SECONDS, PayoutEvidenceError, check_expiry
from ekido_verifier.secure_verdict import sign_checked_verdict

import test_one_verdict
import test_payout_check
import test_secure_verdict

NOW = 1_795_000_000  # a fixed "now" (late November 2026)
DAY = MAX_VERDICT_LIFETIME_SECONDS


class CheckExpiry(unittest.TestCase):
    def test_the_window_is_after_now_and_up_to_one_day(self):
        self.assertEqual(DAY, 86_400)
        for expiry in (NOW + 1, NOW + 600, NOW + 3600, NOW + DAY):  # one hour is what the coordinator asks for; both edges are inclusive of the day
            with self.subTest(expiry=expiry):
                check_expiry(expiry, NOW)

    def test_an_expired_or_too_distant_expiry_is_refused(self):
        for expiry in (NOW, NOW - 1, 0, NOW + DAY + 1, 1_900_000_000, 2**63):
            with self.subTest(expiry=expiry), self.assertRaises(PayoutEvidenceError):
                check_expiry(expiry, NOW)

    def test_only_a_whole_number_of_seconds_counts(self):
        for junk in (None, "1795003600", 1795003600.0, True, [], {}):
            with self.subTest(expiry=junk), self.assertRaises(PayoutEvidenceError):
                check_expiry(junk, NOW)


class SigningRespectsTheWindow(unittest.TestCase):
    def setUp(self):
        self.suite = test_secure_verdict.SecureVerdict("test_signs_correct_payout_using_configured_chain")
        self.suite.setUp()
        self.f = self.suite.fixture

    def sign(self, expiry=..., refund=False):
        f = self.suite.failing_inputs() if refund else self.f
        if expiry is ...:
            expiry = NOW + 3600
        f.inputs["expiry"] = expiry
        with patch("ekido_verifier.secure_verdict.read_chain_context", return_value=f.chain) as reader:
            try:
                return sign_checked_verdict(f.inputs, f.spec, f.policy, rpc_url="http://independent-rpc", chain_id=31337, escrow_address=f.chain["contract"],
                                            key=self.suite.key, own_final_reports=f.own_reports, now=NOW), reader
            except PayoutEvidenceError as error:
                return error, reader

    def test_a_payout_and_a_refund_are_signed_with_a_one_hour_expiry(self):
        for refund in (False, True):
            with self.subTest(refund=refund):
                self.setUp()
                result, _ = self.sign(refund=refund)
                self.assertIsInstance(result, str)

    def test_a_payout_or_a_refund_with_a_distant_or_past_expiry_is_refused_before_the_chain_is_read(self):
        for refund in (False, True):
            for expiry in (NOW + DAY + 1, 1_900_000_000, NOW, NOW - 3600):
                with self.subTest(refund=refund, expiry=expiry):
                    self.setUp()
                    result, reader = self.sign(expiry=expiry, refund=refund)
                    self.assertIsInstance(result, PayoutEvidenceError)
                    reader.assert_not_called()  # cheap check first: no RPC for a verdict that could never be signed

    def test_a_missing_or_wrong_typed_expiry_is_a_refusal_not_a_crash(self):
        for expiry in (None, "soon", 1_795_003_600.5):
            with self.subTest(expiry=expiry):
                self.setUp()
                result, _ = self.sign(expiry=expiry)
                self.assertIsInstance(result, PayoutEvidenceError)
        self.setUp()
        del self.f.inputs["expiry"]
        with patch("ekido_verifier.secure_verdict.read_chain_context", return_value=self.f.chain):
            with self.assertRaises(PayoutEvidenceError):
                sign_checked_verdict(self.f.inputs, self.f.spec, self.f.policy, rpc_url="http://independent-rpc", chain_id=31337, escrow_address=self.f.chain["contract"],
                                     key=self.suite.key, own_final_reports=self.f.own_reports, now=NOW)


class RetryWithANewExpiry(unittest.TestCase):
    """The one-verdict rule compares what was decided, not when it expires: a retry after the first expiry must still be signed."""

    def test_the_same_verdict_with_a_later_expiry_is_signed_again(self):
        stack = test_one_verdict.OneVerdictPerJob("test_asking_again_for_the_same_verdict_is_fine")
        stack.setUp()
        self.addCleanup(stack.doCleanups)
        first, later = dict(stack.payout), dict(stack.payout)
        first["expiry"], later["expiry"] = int(time.time()) + 600, int(time.time()) + 3000
        one = stack.sign(first)
        again = stack.sign(later)
        self.assertIsNotNone(one)
        self.assertIsNotNone(again)
        self.assertNotEqual(one, again)  # a different expiry is a different signature

if __name__ == "__main__":
    unittest.main()
