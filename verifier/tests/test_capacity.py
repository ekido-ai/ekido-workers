import unittest
from unittest.mock import Mock, patch

from ekido_verifier.capacity import check_assignment, claim_body, use_half_weights


class VerificationCapacity(unittest.TestCase):
    def test_server_and_unknown_memory_do_not_offer(self):
        with patch("ekido_verifier.capacity.available_ram", side_effect=OSError) as read:
            self.assertEqual(claim_body("a", None, "cpu"), {"address": "a"})
            read.assert_not_called()
            self.assertEqual(claim_body("a", "p", "cpu"), {"address": "a"})

    def test_free_ram_is_rounded_down(self):
        with patch("ekido_verifier.capacity.available_ram", return_value=8192 * 2**20 - 1):
            self.assertEqual(claim_body("a", "p", "cpu"),
                             {"address": "a", "provider_id": "p", "device": "cpu", "free_mib": 8191})

    def test_gpu_reports_free_on_selected_device(self):
        torch = Mock()
        torch.cuda.mem_get_info.return_value = (4096 * 2**20, 8192 * 2**20)
        with patch.dict("sys.modules", torch=torch):
            self.assertEqual(claim_body("a", "p", "cuda:1"),
                             {"address": "a", "provider_id": "p", "device": "cuda", "free_mib": 4096})
            torch.cuda.mem_get_info.assert_called_once_with("cuda:1")

    def test_server_and_wrong_provider_refuse_large_final_before_loading(self):
        task = {"is_final": True, "spec": {"model": {"id": "Qwen/Qwen2.5-1.5B-Instruct"}}}
        for pid in (None, "p"):
            with self.assertRaises(ValueError):
                check_assignment(task, pid)
        task["verification_provider_id"] = "p"
        check_assignment(task, "p")
        with self.assertRaises(ValueError):
            check_assignment(task, "other")
        check_assignment(dict(task, is_final=False), None)

    def test_only_large_cuda_evaluation_uses_half_weights(self):
        large = {"model": {"id": "Qwen/Qwen2.5-1.5B-Instruct"}}
        self.assertTrue(use_half_weights(large, "cuda"))
        self.assertFalse(use_half_weights(large, "cpu"))
        self.assertFalse(use_half_weights({"model": {"id": "Qwen/Qwen2.5-0.5B-Instruct"}}, "cuda"))
