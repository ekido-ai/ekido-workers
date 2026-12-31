"""A verifier process: pulls evaluation tasks, judges them, and returns signed reports.

    python -m ekido_verifier.worker --coordinator http://127.0.0.1:8000 --key 0x... --device cuda

Each verifier has its own key. In this prototype the team operates them all, so this is a permissioned
set, and the product says so.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from decimal import Decimal
from pathlib import Path

from eth_account import Account

from ekido_core import distill_contract
from ekido_core.recipes import recipe
from ekido_core.settlement import build_verdict
from ekido_core.checkpoint_files import checkpoint_files
from ekido_core.transfer import download_blob
from ekido_core.canonical import document_hash
from ekido_core import jobkeys
from ekido_core.checkpoint_crypto import CheckpointError, ciphertext_name, decrypt_checkpoint_files
from ekido_core.signing import sign_document, sign_verdict, verify_document

from . import generated_rows
from .capacity import check_assignment, claim_body
from .evaluate import base_cache_key, evaluate_checkpoint, load_eval_set, sign_report
from .secure_verdict import sign_checked_verdict
from .trusted_chain import ChainReadError

log = logging.getLogger("gpuchain.verifier")
PROGRESS_INTERVAL_SECONDS = 5.0
PROGRESS_TIMEOUT_SECONDS = 5.0
PROGRESS_MAX_FAILURES = 3


def _trim_checkpoint_cache(cache: dict, limit: int = 8) -> None:
    """Bound checkpoint entries without discarding baselines for unfinished jobs."""
    checkpoints = [key for key in cache if not str(key[1]).startswith('baseline:')]
    for key in checkpoints[:-limit] if limit else checkpoints:
        cache.pop(key, None)


def judge_generation(task: dict) -> dict:
    """Whether generated rows may be shown to the customer and trained on. The device's own report can only count against it."""
    data = task["rows_jsonl"].encode("utf-8")
    source = recipe(task["recipe_id"]).columns[0]
    seeds = [json.loads(line)[source] for line in task["seeds_jsonl"].split("\n") if line]
    count, reasons = 0, []
    try:
        verdict = generated_rows.check_generated_jsonl(data, task["recipe_id"], test_input_hashes=task["test_input_sha256"], seed_inputs=seeds)
        count, reasons = verdict.rows, list(verdict.reasons)
        if verdict.passed:
            rows = [json.loads(line) for line in data.decode("utf-8").split("\n") if line]
            if distill_contract.jsonl_bytes(rows) != data:
                reasons.append("NOT_CANONICAL")
            if generated_rows.check_report(task["report"], verdict):
                reasons.append("REPORT_MISMATCH")
        elif not reasons:
            reasons.append("REFUSED")
    except (ValueError, TypeError, KeyError, RecursionError):  # built to break the check: that is a refusal, not a reason to stop
        reasons = ["UNREADABLE"]
    return {"passed": not reasons, "reasons": reasons, "rows": count, "rows_sha256": hashlib.sha256(data).hexdigest()}


def verdict_from_inputs(inputs: dict) -> dict:
    """Must stay identical to the coordinator's derivation, or signatures won't reach quorum."""
    return build_verdict(
        onchain_job_id=inputs["onchain_job_id"],
        passed=inputs["passed"],
        final_checkpoint_hash=inputs["final_checkpoint_hash"],
        lineage=inputs["lineage"],
        reports=inputs["reports"],
        payouts={address: Decimal(amount) for address, amount in inputs["payouts"].items()},
        refund=Decimal(inputs["refund"]),
        budget=Decimal(inputs["budget"]),
        expiry=inputs["expiry"],
    )


def check_verdict_inputs(inputs: dict, own_address: str, own_final_passes: set) -> str | None:
    """A verifier's independent check on what the coordinator proposed. Returns why it's refused, or None."""
    if inputs["passed"]:
        if (inputs["job_id"], inputs["final_checkpoint_hash"]) not in own_final_passes:
            return "this verifier didn't itself pass that final checkpoint"
        if not inputs["lineage"] or inputs["lineage"][-1] != inputs["final_checkpoint_hash"]:
            return "the lineage doesn't end at the final checkpoint"
    elif inputs["payouts"]:
        return "a failed job can't pay anyone"
    return None


class Verifier:
    def __init__(self, coordinator: str, key: str, device: str, eval_examples: int | None, poll_seconds: float = 1.0, *, rpc_url: str | None = None, chain_id: int | None = None, escrow_address: str | None = None, unsafe_local_demo: bool = False, state_dir: str | None = None, provider_id: str | None = None):
        self.base = coordinator.rstrip("/")
        self.key = key
        self.address = Account.from_key(key).address
        self.device = device
        self.provider_id = provider_id
        self.eval_examples = eval_examples
        self.poll_seconds = poll_seconds
        self.checks_generations = True
        self.token: str | None = None
        # Tokenizing the evaluation set is slow, so it's kept between tasks.
        self._eval_sets: dict[str, object] = {}
        self._reference_cache: dict = {}
        self.signed_pass: set[tuple[str, str]] = set()  # Final checkpoints this verifier itself passed.
        self.final_reports: dict[tuple[str, str], str] = {}
        self.final_context: dict[tuple[str, str], tuple[dict, dict]] = {}
        self.final_signed: dict[tuple[str, str], dict] = {}  # The signed reports themselves, to answer a repeated asking.
        self.signed_verdicts: dict[str, tuple[bool, str]] = {}  # job id -> (passed, checkpoint) of the verdict this verifier signed
        self.rpc_url, self.chain_id, self.escrow_address = rpc_url, chain_id, escrow_address
        self.unsafe_local_demo = unsafe_local_demo
        self.state_dir = Path(state_dir) if state_dir else None

    def _record_final_report(self, report: dict, spec: dict, policy: dict) -> None:
        report_key = (report["job_id"], report["checkpoint_hash"])
        context = json.loads(json.dumps((spec, policy)))
        if self.state_dir is not None:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            name = document_hash({"job_id": report_key[0], "checkpoint_hash": report_key[1], "verifier": self.address.lower()}) + ".json"
            fd, temporary = tempfile.mkstemp(prefix=".verifier-", suffix=".tmp", dir=self.state_dir)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as output:
                    saved = {"report": report, "spec": context[0], "policy": context[1]}
                    saved["signature"] = sign_document(saved, self.key)[1]
                    json.dump(saved, output)
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(temporary, self.state_dir / name)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        if report['verdict'] == 'PASS':
            self.signed_pass.add(report_key)
        self.final_reports[report_key] = document_hash(report)
        self.final_context[report_key] = context
        self.final_signed[report_key] = json.loads(json.dumps(report))

    def _restore_final_report(self, report_key: tuple[str, str]) -> None:
        if self.state_dir is None:
            return
        name = document_hash({"job_id": report_key[0], "checkpoint_hash": report_key[1], "verifier": self.address.lower()}) + ".json"
        try:
            with (self.state_dir / name).open(encoding="utf-8") as source:
                saved = json.load(source)
            report, spec, policy = saved["report"], saved["spec"], saved["policy"]
            if not verify_document(saved, saved["signature"], self.address) or (report["job_id"], report["checkpoint_hash"]) != report_key or report["is_final"] is not True or report["verdict"] not in ("PASS", "FAIL") or report["signer"].lower() != self.address.lower() or report["policy_hash"] != document_hash(policy) or not verify_document(report, report["signature"], self.address):
                raise ValueError("invalid saved final report")
            self.final_reports[report_key] = document_hash(report)
            self.final_context[report_key] = (spec, policy)
            self.final_signed[report_key] = report
        except FileNotFoundError:
            return
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
            log.warning("refusing saved verifier context: %s", exc)

    def _earlier_final_report(self, task: dict) -> dict | None:
        """This verifier's own signed report for the same final check, if it already did it. The coordinator waits a limited time and
        then asks again under a new task; a check that outlasts the wait would otherwise be computed again every time and never counted.
        Only an identical asking is answered this way: same job, checkpoint, reference, spec and policy."""
        if not task.get("is_final") or not task.get("checkpoint_hash"):
            return None
        report_key = (task["job_id"], task["checkpoint_hash"])
        if report_key not in self.final_signed:
            self._restore_final_report(report_key)
        report = self.final_signed.get(report_key)
        if report is None:
            return None
        spec, policy = self.final_context[report_key]
        same = (report.get("reference_checkpoint_hash") == task.get("reference_hash")
                and document_hash(spec) == document_hash(task["spec"])
                and document_hash(policy) == document_hash(task["policy"]))
        return json.loads(json.dumps(report)) if same else None

    # -- one final verdict per job ------------------------------------------------------------------------------------------------------
    # The escrow takes whichever verdict the coordinator submits first, and each verdict is checked on its own evidence. So this verifier
    # must never sign both a payout and a refund for one job (it could hold a final PASS for one checkpoint and a final FAIL for another).
    # What it signed is kept in memory and in a small signed file, so a restart does not forget it.

    def _verdict_record_path(self, job_id: str) -> Path | None:
        if self.state_dir is None:
            return None
        return self.state_dir / ("verdict-" + document_hash({"job_id": job_id, "verifier": self.address.lower()}) + ".json")

    def _verdict_signed_before(self, job_id: str) -> tuple[bool, str] | None:
        """(passed, checkpoint) of the verdict this verifier signed for the job, or None. Raises ValueError for a record that does not verify."""
        if job_id in self.signed_verdicts:
            return self.signed_verdicts[job_id]
        path = self._verdict_record_path(job_id)
        if path is None:
            return None
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            raise ValueError("the saved record of an earlier verdict cannot be read") from exc
        try:
            ok = (isinstance(saved, dict) and saved["kind"] == "ekido.verifier.verdict.v1" and saved["job_id"] == job_id and saved["signer"].lower() == self.address.lower()
                  and type(saved["passed"]) is bool and isinstance(saved["checkpoint"], str) and verify_document(saved, saved["signature"], self.address))
        except (KeyError, TypeError, AttributeError, ValueError):
            ok = False
        if not ok:
            raise ValueError("the saved record of an earlier verdict does not verify")
        self.signed_verdicts[job_id] = (saved["passed"], saved["checkpoint"])
        return self.signed_verdicts[job_id]

    def _saved_pass_for_job(self, job_id: str) -> bool:
        """Whether a saved final report says this verifier passed a checkpoint of the job. `signed_pass` is memory only, so after a
        restart the saved reports are what remembers it. A report for the job that says PASS counts, and so does one for the job that no
        longer verifies: a refund is not signed when the record of the evaluation is in doubt."""
        if self.state_dir is None:
            return False
        for path in self.state_dir.glob("*.json"):
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                if "report" not in saved or saved["report"]["job_id"] != job_id:
                    continue  # a verdict record, another job's report, or another kind of file
                intact = verify_document(saved, saved["signature"], self.address)
                if not intact or saved["report"]["verdict"] == "PASS":
                    return True
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                log.warning("ignoring unreadable verifier state file %s: %s", path.name, exc)
        return False

    def _one_verdict_refusal(self, inputs: dict) -> tuple[str, str] | None:
        """Why this verifier must not sign the proposed verdict, or None. Called before signing, with the verdict's job and kind."""
        job_id, passed = inputs.get("job_id"), inputs.get("passed")
        checkpoint = inputs.get("final_checkpoint_hash") if passed is True else inputs.get("failure_checkpoint_hash")
        try:
            earlier = self._verdict_signed_before(job_id)
        except ValueError as exc:
            return "OTHER", str(exc)
        if earlier is not None and earlier != (passed, checkpoint):
            return "SECOND_VERDICT", "it already signed a different final verdict for this job"
        if passed is False and (any(job == job_id for job, _ in self.signed_pass) or self._saved_pass_for_job(job_id)):
            return "INPUTS_MISMATCH", "it holds a final PASS report for this job, so it will not sign a refund"
        return None

    def _remember_verdict(self, inputs: dict) -> None:
        job_id, passed = inputs["job_id"], inputs["passed"]
        checkpoint = inputs["final_checkpoint_hash"] if passed is True else inputs["failure_checkpoint_hash"]
        self.signed_verdicts[job_id] = (passed, checkpoint)
        path = self._verdict_record_path(job_id)
        if path is None:
            return
        record = {"kind": "ekido.verifier.verdict.v1", "job_id": job_id, "passed": passed, "checkpoint": checkpoint, "signer": self.address.lower()}
        record["signature"] = sign_document(record, self.key)[1]
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".verdict-", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as output:
                json.dump(record, output)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _call(self, method: str, path: str, body=None, timeout: float = 120):
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(self.base + path, data=data, method=method, headers=headers)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read() or b"null")

    def login(self) -> None:
        message = {"kind": "gpuchain.verifier.session.v1", "address": self.address, "ts": int(time.time())}
        _, signature = sign_document(message, self.key)
        self.token = self._call("POST", "/verifier/session", {"message": message, "signature": signature})["token"]

    def _download(self, digest: str, target: Path, expected_bytes: int) -> None:
        download_blob(self.base, self.token, digest, target, expected_bytes, timeout=300)

    def _job_key_identity(self, job_id: str) -> str:
        """The job's key for the evaluation this verifier has claimed (ticket A12). It makes a one-off key pair, sends only the public half,
        and decrypts the coordinator's answer. The result lives in memory for this task and is never written or logged. If the coordinator
        refuses (HTTP error) nothing is reported for the task: a missing key is not a verdict."""
        ours = jobkeys.create_job_key()
        reply = self._call("POST", "/verifier/tasks/job-key", {"address": self.address, "job_id": job_id, "recipient": ours.recipient})
        sealed = base64.b64decode(reply["ciphertext_b64"], validate=True)
        return jobkeys.decrypt_bytes(sealed, ours.identity).decode("ascii")

    def _fetch_checkpoint(self, manifest: dict, directory: Path, identity: str | None = None) -> Path:
        files = checkpoint_files(manifest)
        directory.mkdir(parents=True, exist_ok=True)
        if manifest.get("format") == "GPCK/2":
            if not identity:
                raise ValueError("the job key is needed to read an encrypted checkpoint")
            blobs = directory.parent / (directory.name + "_blobs")
            blobs.mkdir(parents=True, exist_ok=True)
            try:
                for name, entry in files.items():
                    self._download(entry["sha256"], blobs / ciphertext_name(name), entry["bytes"])  # checked against the manifest's hash of the stored bytes
                decrypt_checkpoint_files(blobs, manifest, identity, directory)
            except CheckpointError as exc:
                if exc.code == "DECRYPT_FAILED":
                    raise  # a key and a blob that do not fit could be either side's fault: report nothing rather than guess
                # The blob or the manifest does not hold together (a size or hash that differs): leave no tensor files, so the
                # normal evaluation refuses the checkpoint and reports FAIL with its usual reason.
                log.warning("checkpoint refused before evaluation: %s", exc.code)
            finally:
                shutil.rmtree(blobs, ignore_errors=True)
        else:
            for name, entry in files.items():
                self._download(entry["sha256"], directory / name, entry["bytes"])
        (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return directory

    def _eval_set(self, spec: dict):
        key = document_hash(spec)
        if key not in self._eval_sets:
            started = time.perf_counter()
            if spec.get("template") == "llm-lora/v1":
                # The customer's dataset is one blob in the artifact store; the download is checked against its hash.
                with tempfile.TemporaryDirectory(prefix="dataset_") as tmp:
                    self._download(spec["dataset"]["sha256"], Path(tmp) / "dataset.jsonl", spec["dataset"]["bytes"])
                    self._eval_sets[key] = load_eval_set(spec, data_dir=Path(tmp))
            else:
                self._eval_sets[key] = load_eval_set(spec, self.eval_examples)
            log.info("evaluation set ready in %.1fs", time.perf_counter() - started)
        return self._eval_sets[key]

    def _make_progress_sender(self, task_id: str | None):
        """Throttled best-effort progress updates. Stops for this task after a 404 (older coordinator), or after a few
        failures in a row, so a coordinator that hangs can't slow the check down."""
        state: dict = {"last_sent": None, "last": None, "sent": None, "disabled": not task_id, "failures": 0}

        def send(done: int, total: int) -> None:
            if state["disabled"] or total < 1:
                return
            last_sent = state["last_sent"]
            if last_sent is not None and time.monotonic() - last_sent < PROGRESS_INTERVAL_SECONDS:
                return
            try:
                self._call(
                    "POST",
                    "/verifier/tasks/progress",
                    {"address": self.address, "task_id": task_id, "done": done, "total": total},
                    timeout=PROGRESS_TIMEOUT_SECONDS,
                )
                state["sent"], state["failures"] = (done, total), 0
            except Exception as exc:
                state["failures"] += 1
                state["disabled"] = getattr(exc, "code", None) == 404 or state["failures"] >= PROGRESS_MAX_FAILURES
            state["last_sent"] = time.monotonic()  # after the call: a slow one must not be followed by another at once

        def on_progress(done: int, total: int) -> None:
            state["last"] = (done, total)
            send(done, total)

        def finish() -> None:
            if state["disabled"] or state["last"] is None or state["last"] == state["sent"]:
                return
            done, total = state["last"]
            state["last_sent"] = None
            send(done, total)

        return on_progress, finish

    def _refused(self, job_id: str, kind: str, code: str) -> None:
        """Diagnostics must never affect a decision or the session."""
        if not self.token or not job_id:
            return
        try:
            self._call("POST", "/verifier/refusals", {"job_id": job_id, "kind": kind, "code": code}, timeout=2)
        except Exception:
            pass

    def handle(self, task: dict) -> dict:
        try:
            return self._evaluate(task)
        except Exception as exc:
            if isinstance(exc, jobkeys.JobKeyError) or (isinstance(exc, urllib.error.HTTPError) and exc.url == self.base + "/verifier/tasks/job-key"):
                code = "KEY_REFUSED"
            elif isinstance(exc, (ValueError, KeyError, TypeError, AttributeError)):
                code = "INVALID_TASK"
            else:
                code = "OTHER"
            self._refused(task.get("job_id"), "evaluation", code)
            raise

    def check_generation(self) -> bool:
        """Checks the rows of one generation job (distill-gen/v1), if any wait. False when there was nothing to do."""
        if not self.checks_generations:
            return False
        try:
            task = self._call("POST", "/verifier/generations/claim", {"address": self.address})
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            self.checks_generations = False  # a Coordinator from before this route
            return False
        if task is None:
            return False
        verdict = judge_generation(task)
        log.info("generation job %s: %s rows, %s", task["job_id"], verdict["rows"], "passed" if verdict["passed"] else "refused: " + ", ".join(verdict["reasons"]))
        self._call("POST", "/verifier/generations", {"address": self.address, "job_id": task["job_id"], "fencing_token": task["fencing_token"],
                                                     **{k: verdict[k] for k in ("rows_sha256", "passed", "reasons")}})
        return True

    def _evaluate(self, task: dict) -> dict:
        check_assignment(task, self.provider_id)
        earlier = self._earlier_final_report(task)
        if earlier is not None:
            log.info("job %s: final check already done, sending the signed %s again", task["job_id"], earlier["verdict"])
            return earlier
        with tempfile.TemporaryDirectory(prefix="verify_") as tmp:
            root = Path(tmp)
            encrypted = any((m or {}).get("format") == "GPCK/2" for m in (task["manifest"], task.get("reference_manifest")))
            identity = self._job_key_identity(task["job_id"]) if encrypted else None  # once per task, for the candidate and the reference
            checkpoint = self._fetch_checkpoint(task["manifest"], root / "candidate", identity)
            reference = self._fetch_checkpoint(task["reference_manifest"], root / "reference", identity) if task.get("reference_manifest") else None
            identity = None
            started = time.perf_counter()
            on_progress, finish_progress = self._make_progress_sender(task.get("task_id"))
            report = evaluate_checkpoint(
                job_id=task["job_id"],
                spec=task["spec"],
                policy=task["policy"],
                eval_set=self._eval_set(task["spec"]),
                checkpoint_dir=checkpoint,
                reference_dir=reference,
                expected_signer=task.get("expected_signer"),
                provider_signature=task["manifest"].get("signature"),
                is_final=task["is_final"],
                device=self.device,
                reference_cache=self._reference_cache,
                on_progress=on_progress,
            )
            finish_progress()
            # A candidate often becomes the next reference, so keep only recent entries.
            _trim_checkpoint_cache(self._reference_cache)
            log.info("step %s: %s %s in %.1fs", task["manifest"].get("logical_step"), report["verdict"], report["reasons"], time.perf_counter() - started)
            signed_report = sign_report(report, self.key)
            if report["is_final"]:
                self._record_final_report(signed_report, task["spec"], task["policy"])
                self._reference_cache.pop(base_cache_key(task['job_id'], task['spec'], report['eval_set_hash']), None)
            return signed_report

    def sign_verdict_task(self, inputs: dict) -> str | None:
        """Signs a payment only if it matches this verifier's own evaluation. Returns None to refuse."""
        if not self.unsafe_local_demo:
            if not (self.rpc_url and self.chain_id and self.escrow_address):
                log.warning("refusing verdict: verifier has no trusted chain configuration")
                self._refused(inputs.get("job_id"), "verdict", "NO_CHAIN_CONFIG")
                return None
            report_key = (inputs.get("job_id"), inputs.get("final_checkpoint_hash") if inputs.get("passed") is True else inputs.get("failure_checkpoint_hash"))
            if report_key not in self.final_context:
                self._restore_final_report(report_key)
            context = self.final_context.get(report_key)
            if context is None:
                log.warning("refusing verdict: no locally observed final evaluation context")
                self._refused(inputs.get("job_id"), "verdict", "NO_LOCAL_REPORT")
                return None
            refusal = self._one_verdict_refusal(inputs)
            if refusal:
                code, reason = refusal
                log.warning("refusing verdict for job %s: %s", inputs.get("job_id"), reason)
                self._refused(inputs.get("job_id"), "verdict", code)
                return None
            try:
                signature = sign_checked_verdict(inputs, *context, rpc_url=self.rpc_url, chain_id=self.chain_id, escrow_address=self.escrow_address, key=self.key, own_final_reports=self.final_reports)
                self._remember_verdict(inputs)  # only after the verdict was checked and signed
                return signature
            except (ValueError, OSError) as exc:
                log.warning("refusing unchecked verdict: %s", exc)
                self._refused(inputs.get("job_id"), "verdict", "OTHER" if isinstance(exc, (OSError, ChainReadError)) else "INPUTS_MISMATCH")
                return None
        if inputs.get("chain_id") != 31337:
            log.warning("refusing unsafe demo verdict outside chain 31337")
            self._refused(inputs.get("job_id"), "verdict", "INPUTS_MISMATCH")
            return None
        refusal = check_verdict_inputs(inputs, self.address, self.signed_pass)
        if refusal:
            log.warning("refusing to sign the verdict for job %s: %s", inputs.get("job_id"), refusal)
            self._refused(inputs.get("job_id"), "verdict", "INPUTS_MISMATCH")
            return None
        verdict = verdict_from_inputs(inputs)
        return sign_verdict(verdict, inputs["chain_id"], inputs["contract"], self.key)

    def run_forever(self) -> None:
        while True:
            try:
                if self.token is None:
                    self.login()
                    log.info("verifier %s connected", self.address)
                verdict_task = self._call("POST", "/verifier/verdicts/claim", {"address": self.address})
                if verdict_task:
                    try:
                        signature = self.sign_verdict_task(verdict_task)
                    except (ValueError, KeyError, TypeError, AttributeError):
                        self._refused(verdict_task.get("job_id"), "verdict", "INVALID_TASK")
                        raise
                    if signature:
                        self._call("POST", "/verifier/verdicts", {"job_id": verdict_task["job_id"], "signature": signature})
                    continue
                task = self._call("POST", "/verifier/tasks/claim", claim_body(self.address, self.provider_id, self.device))
                if not task:
                    if not self.check_generation():
                        time.sleep(self.poll_seconds)
                    continue
                self._call("POST", "/verifier/evaluations", {"task_id": task["task_id"], "report": self.handle(task)})
            except urllib.error.HTTPError as exc:
                log.warning("coordinator refused: %s %s", exc.code, exc.read()[:200])
                self.token = None
                time.sleep(self.poll_seconds * 3)
            except (urllib.error.URLError, OSError) as exc:
                log.warning("coordinator unreachable: %s", exc)
                time.sleep(self.poll_seconds * 3)
            except (ValueError, KeyError, TypeError, AttributeError, jobkeys.JobKeyError) as exc:
                # Invalid evidence must not crash the verifier or count as an approval.
                log.warning("refusing invalid verifier task: %s", exc)
                time.sleep(self.poll_seconds * 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinator", required=True)
    parser.add_argument("--key", default=os.environ.get("VERIFIER_KEY"), help="Or set VERIFIER_KEY.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--provider-id", help="Offer this device for large final checks. Must match the coordinator mapping.")
    parser.add_argument("--eval-examples", type=int, help="Must match the set fixed in the job's policy.")
    parser.add_argument("--rpc-url", default=os.environ.get("VERIFIER_RPC_URL"), help="Verifier's independently configured trusted RPC.")
    parser.add_argument("--chain-id", type=int, default=os.environ.get("VERIFIER_CHAIN_ID"), help="Trusted chain ID.")
    parser.add_argument("--escrow-address", default=os.environ.get("VERIFIER_ESCROW_ADDRESS"), help="Trusted escrow address.")
    parser.add_argument("--state-dir", default=os.environ.get("VERIFIER_STATE_DIR"), help="Private local directory for signed final evaluation context across restarts.")
    parser.add_argument("--unsafe-local-demo-verdicts", action="store_true", help="INSECURE: trust coordinator payouts for local chain 31337 demonstrations only.")
    args = parser.parse_args()
    if not args.key:
        parser.error("--key or VERIFIER_KEY is required")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if args.unsafe_local_demo_verdicts:
        log.warning("INSECURE local demo verdicts enabled: coordinator can redirect payouts")
    Verifier(args.coordinator, args.key, args.device, args.eval_examples, rpc_url=args.rpc_url, chain_id=args.chain_id, escrow_address=args.escrow_address, unsafe_local_demo=args.unsafe_local_demo_verdicts, state_dir=args.state_dir, provider_id=args.provider_id).run_forever()


if __name__ == "__main__":
    main()
