"""Progress reporting during verifier checks: throttling, 404/error handling, and byte-identical reports."""

import importlib.util
import json
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from ekido_core.canonical import document_hash
from ekido_core.signing import verify_document

HAVE_EVAL = all(importlib.util.find_spec(name) for name in ("torch", "numpy"))
HAVE_ML = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "peft"))

KEY = "0x" + "1" * 64
SPEC = {"template": "llm-lora/v1", "recipe_id": "review-sentiment", "model": {"id": "m", "revision": "a" * 40}}
POLICY = {"eval_set_hash": "e" * 64}
TASK = {
    "task_id": "task-1",
    "job_id": "job-1",
    "is_final": True,
    "spec": SPEC,
    "policy": POLICY,
    "manifest": {"format": "GPCK/1", "logical_step": 10},
    "reference_manifest": None,
    "expected_signer": None,
}
BASE_REPORT = {
    "schema_version": 1,
    "job_id": "job-1",
    "checkpoint_hash": "c" * 64,
    "reference_checkpoint_hash": None,
    "policy_hash": "p" * 64,
    "eval_set_hash": "e" * 64,
    "eval_version_hash": "v" * 64,
    "is_final": True,
    "n_examples": 4,
    "metrics": {"accuracy": 1.0, "score": 1.0, "metric": "accuracy"},
    "verdict": "PASS",
    "reasons": [],
    "device": "cpu",
    "created_at": "2026-12-27T00:00:00+00:00",
}


def make_http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://coordinator.invalid/verifier/tasks/progress", code, "err", {}, None)


@unittest.skipUnless(HAVE_EVAL, "torch and numpy are required to import ekido_verifier.worker")
class WorkerProgressTests(unittest.TestCase):
    def make_worker(self):
        from ekido_verifier.worker import Verifier

        v = Verifier("http://coordinator.invalid", KEY, "cpu", None)
        v.token = "tok-123"
        return v

    def run_task(self, v, steps, times, call_impl, task=None):
        from ekido_verifier import worker

        calls_index = [0]

        def now():
            i = min(calls_index[0], len(times) - 1)
            calls_index[0] += 1
            return times[i]

        def fake_eval(**kwargs):
            on_progress = kwargs["on_progress"]
            for done, total in steps:
                on_progress(done, total)
            return dict(BASE_REPORT)

        with mock.patch.object(worker.time, "monotonic", side_effect=now), \
                mock.patch.object(v, "_fetch_checkpoint", return_value=Path(".")), \
                mock.patch.object(v, "_eval_set", return_value=object()), \
                mock.patch.object(worker, "evaluate_checkpoint", side_effect=fake_eval), \
                mock.patch.object(v, "_call", side_effect=call_impl):
            return v.handle(task or TASK)

    def test_normal_progress_and_throttling_with_final_flush(self):
        v = self.make_worker()
        calls = []

        def record(method, path, body=None, timeout=120):
            calls.append((method, path, body, timeout))
            return {"ok": True}

        # t=0 sends (1,4); t=1,2,3 throttled; t=6 sends (4,4) -> finish sees it was already sent.
        self.run_task(v, [(1, 4), (2, 4), (3, 4), (4, 4)], [0.0, 1.0, 2.0, 3.0], record)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], ("POST", "/verifier/tasks/progress", {"address": v.address, "task_id": "task-1", "done": 1, "total": 4}, 5.0))
        self.assertEqual(calls[1], ("POST", "/verifier/tasks/progress", {"address": v.address, "task_id": "task-1", "done": 4, "total": 4}, 5.0))

        # Five-second spacing sends again during evaluation and skips duplicate flush when already sent.
        calls.clear()
        self.run_task(v, [(1, 4), (2, 4), (3, 4), (4, 4)], [0.0, 2.0, 5.0, 10.0], record, task={**TASK, "task_id": "task-2", "is_final": False})
        self.assertEqual([c[2]["done"] for c in calls], [1, 3, 4])

    def test_failing_and_404_progress_calls_leave_report_hash_and_signature_identical(self):
        from ekido_verifier.evaluate import sign_report

        expected = sign_report(dict(BASE_REPORT), KEY)
        expected_bytes = json.dumps(expected, sort_keys=True).encode()
        expected_hash = document_hash(expected)
        self.assertTrue(verify_document(expected, expected["signature"], expected["signer"]))

        # Coordinator returns 500: swallowed, throttled, final flush tries once more, report unchanged.
        v_fail = self.make_worker()
        attempts = []

        def fail_500(method, path, body=None, timeout=120):
            attempts.append(body["done"])
            raise make_http_error(500)

        got_fail = self.run_task(v_fail, [(1, 4), (2, 4), (3, 4), (4, 4)], [0.0, 1.0, 2.0, 3.0], fail_500)
        self.assertEqual(attempts, [1, 4])
        self.assertEqual(json.dumps(got_fail, sort_keys=True).encode(), expected_bytes)
        self.assertEqual(document_hash(got_fail), expected_hash)
        self.assertEqual(got_fail["signature"], expected["signature"])

        # Coordinator returns 404: stops sending for this task (including final flush), report unchanged.
        v_404 = self.make_worker()
        attempts_404 = []

        def fail_404(method, path, body=None, timeout=120):
            attempts_404.append((body["task_id"], body["done"]))
            raise make_http_error(404)

        got_404 = self.run_task(v_404, [(1, 4), (2, 4), (3, 4), (4, 4)], [0.0, 6.0, 12.0, 18.0], fail_404)
        self.assertEqual(attempts_404, [("task-1", 1)])
        self.assertEqual(json.dumps(got_404, sort_keys=True).encode(), expected_bytes)
        self.assertEqual(document_hash(got_404), expected_hash)
        self.assertEqual(got_404["signature"], expected["signature"])

        # A subsequent task is independent and sends again.
        self.run_task(v_404, [(1, 2), (2, 2)], [0.0, 1.0], fail_404, task={**TASK, "task_id": "task-2", "is_final": False})
        self.assertEqual(attempts_404, [("task-1", 1), ("task-2", 1)])

    def test_a_hanging_coordinator_cannot_slow_the_check_down(self):
        from ekido_verifier import worker

        v = self.make_worker()
        clock, sent_at = [0.0], []

        def hang(*args, **kwargs):
            sent_at.append(clock[0])
            clock[0] += worker.PROGRESS_TIMEOUT_SECONDS
            raise TimeoutError("timed out")

        with mock.patch.object(worker.time, "monotonic", side_effect=lambda: clock[0]), mock.patch.object(v, "_call", side_effect=hang):
            on_progress, finish = v._make_progress_sender("task-1")
            for done in range(1, 101):
                on_progress(done, 100)
                clock[0] += 1.0
            finish()
        self.assertEqual(len(sent_at), worker.PROGRESS_MAX_FAILURES)
        for earlier, later in zip(sent_at, sent_at[1:]):
            self.assertGreaterEqual(later - earlier, 2 * worker.PROGRESS_INTERVAL_SECONDS)

    def test_missing_task_id_sends_no_progress(self):
        v = self.make_worker()
        calls = []
        self.run_task(v, [(1, 2), (2, 2)], [0.0, 6.0], lambda *a, **k: calls.append(a), task={**TASK, "task_id": None})
        self.assertEqual(calls, [])

    def test_bearer_token_is_sent_on_progress_requests(self):
        v = self.make_worker()
        seen = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"ok": true}'

        def fake_urlopen(request, timeout=None):
            seen["url"] = request.full_url
            seen["method"] = request.get_method()
            seen["auth"] = request.get_header("Authorization")
            seen["body"] = json.loads(request.data.decode())
            seen["timeout"] = timeout
            return FakeResponse()

        on_progress, finish = v._make_progress_sender("task-9")
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            on_progress(2, 5)
            finish()
        self.assertEqual(seen["url"], "http://coordinator.invalid/verifier/tasks/progress")
        self.assertEqual(seen["method"], "POST")
        self.assertEqual(seen["auth"], "Bearer tok-123")
        self.assertEqual(seen["body"], {"address": v.address, "task_id": "task-9", "done": 2, "total": 5})
        self.assertLessEqual(seen["timeout"], 5.0)


@unittest.skipUnless(HAVE_ML, "torch, transformers and peft are needed")
class GenerateAnswersAndEvaluateProgressTests(unittest.TestCase):
    def test_generate_answers_calls_on_answer_without_changing_answers(self):
        import torch
        from transformers import AutoModelForCausalLM, Qwen2Config

        from ekido_runtime.llm import generate_answers

        class TinyTokenizer:
            pad_token_id, eos_token_id = 0, 1

            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": [2 + (ord(c) % 30) for c in text]}

            def decode(self, ids, skip_special_tokens=True):
                return "".join(chr(97 + (i % 26)) for i in ids)

        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(
            Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
                        eos_token_id=1, pad_token_id=0, bos_token_id=1)
        )
        prompts = ["one", "two", "three"]
        tok = TinyTokenizer()
        plain = generate_answers(model, tok, prompts, max_new_tokens=3, max_prompt_tokens=16, device="cpu")
        hits = []
        tracked = generate_answers(model, tok, prompts, max_new_tokens=3, max_prompt_tokens=16, device="cpu", on_answer=lambda: hits.append(1))
        self.assertEqual(tracked, plain)
        self.assertEqual(len(hits), len(prompts))

    def test_evaluate_checkpoint_counts_only_rounds_that_run(self):
        import numpy as np
        import torch

        from ekido_core.recipes import eval_version_document
        from ekido_verifier.evaluate import EvalSet, Evaluation, base_cache_key, evaluate_checkpoint

        prompts = ("p1", "p2", "p3")
        refs = ("positive", "positive", "positive")
        eval_set = EvalSet({}, torch.zeros(3), "e" * 64, recipe_id="review-sentiment", prompts=prompts, references=refs, max_prompt_tokens=8)
        policy = {
            "eval_set_hash": eval_set.hash,
            "eval_version_hash": document_hash(eval_version_document("review-sentiment")),
            "confidence": 0.95,
            "bootstrap_resamples": 100,
            "non_inferiority_margin": 0.05,
            "min_absolute": 0.0,
        }
        spec = {"template": "llm-lora/v1", "model": {"id": "test", "revision": "a" * 40}}

        def fake_predict(model, es, device, batch_size=64, *, on_answer=None):
            for _ in es.prompts:
                if on_answer is not None:
                    on_answer()
            return Evaluation(correct=np.array([True, True, True]), predictions=np.array(refs, dtype=object), loss=0.0, score=1.0)

        def fake_load(_spec, path, _device):
            if path is None:
                return "base", None, None
            if str(path) == "ref":
                return "ref", {"kind": "ref"}, None
            return "cand", {"kind": "cand"}, None

        def run(reference_dir, cache, is_final=True):
            events = []
            with mock.patch("ekido_verifier.evaluate.load_model", side_effect=fake_load), \
                    mock.patch("ekido_verifier.evaluate.predict", side_effect=fake_predict), \
                    mock.patch("ekido_verifier.evaluate.manifest_hash", side_effect=lambda m: m["kind"]):
                evaluate_checkpoint(
                    job_id="job", spec=spec, policy=policy, eval_set=eval_set,
                    checkpoint_dir=Path("cand"), reference_dir=reference_dir,
                    expected_signer=None, is_final=is_final, reference_cache=cache,
                    on_progress=lambda d, t: events.append((d, t)),
                )
            return events

        # Final with reference and uncached baseline -> 3 rounds (9 answers).
        self.assertEqual(run(Path("ref"), {}), [(i, 9) for i in range(1, 10)])

        # Final with reference and cached baseline -> 2 rounds (6 answers).
        base_ev = Evaluation(correct=np.array([False, False, False]), predictions=np.array(refs, dtype=object), loss=1.0, score=0.0)
        base_key = base_cache_key("job", spec, eval_set.hash)
        self.assertEqual(run(Path("ref"), {base_key: base_ev}), [(i, 6) for i in range(1, 7)])

        # Final with both reference and baseline cached -> 1 round (3 answers).
        self.assertEqual(run(Path("ref"), {base_key: base_ev, (eval_set.hash, "ref"): base_ev}), [(i, 3) for i in range(1, 4)])

        # Final with reference_dir=None and uncached baseline -> 2 rounds (6 answers).
        self.assertEqual(run(None, {}), [(i, 6) for i in range(1, 7)])

        # Final with reference_dir=None and cached baseline -> 1 round (3 answers).
        self.assertEqual(run(None, {base_key: base_ev}), [(i, 3) for i in range(1, 4)])

        # Report content (apart from created_at) and hash stay identical with or without on_progress.
        def run_report(cb):
            with mock.patch("ekido_verifier.evaluate.load_model", side_effect=fake_load), \
                    mock.patch("ekido_verifier.evaluate.predict", side_effect=fake_predict), \
                    mock.patch("ekido_verifier.evaluate.manifest_hash", side_effect=lambda m: m["kind"]):
                report = evaluate_checkpoint(
                    job_id="job", spec=spec, policy=policy, eval_set=eval_set,
                    checkpoint_dir=Path("cand"), reference_dir=Path("ref"),
                    expected_signer=None, is_final=True, reference_cache={},
                    on_progress=cb,
                )
            report["created_at"] = "fixed"
            return report

        plain = run_report(None)
        tracked = run_report(lambda d, t: None)
        self.assertEqual(json.dumps(tracked, sort_keys=True).encode(), json.dumps(plain, sort_keys=True).encode())
        self.assertEqual(document_hash(tracked), document_hash(plain))


if __name__ == "__main__":
    unittest.main()
