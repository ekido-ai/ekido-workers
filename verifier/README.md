# Verifier

An independent process that judges checkpoints and signs payouts. It uses its own signing key. A trusted provider device can also run a verifier. Two of three verifiers must sign a verdict before the escrow accepts it.

## What it does

1. **Evaluates a candidate checkpoint** (`evaluate.py`). It loads the checkpoint, runs it on the held-out evaluation set in FP32 (FP16 base weights for 1.5B on CUDA) and compares it with the last accepted checkpoint using a paired bootstrap test. The test and its margin are fixed by the policy hash before training starts. The report is `PASS` or `FAIL`, with reason codes such as `NON_INFERIORITY_FAILED` and `WEIGHTS_UNCHANGED`, and is signed.
2. **Checks the payout evidence itself** (`payout_check.py`). It re-derives each provider's pay from signed manifests, signed reports and the agreed terms. The payout numbers in the request are only compared against what it computes.
3. **Reads the chain from its own RPC** (`trusted_chain.py`) for the job's budget, deadline and contract, instead of taking them from the coordinator.
4. **Signs only a checked verdict** (`secure_verdict.py`). It signs the EIP-712 verdict only when the numbers it computed match the ones it was sent, and refuses otherwise.
5. **Runs as a worker** (`worker.py`): pulls evaluation tasks with a lease and returns signed reports.

## Files

| Path | What |
|---|---|
| `ekido_verifier/evaluate.py` | Loads a checkpoint, scores it, compares it with the last accepted one, signs the report |
| `ekido_verifier/payout_check.py` | Recomputes payouts and the fee from signed evidence and refuses anything that doesn't match |
| `ekido_verifier/trusted_chain.py` | Reads job facts from a verifier-configured JSON-RPC and escrow address |
| `ekido_verifier/secure_verdict.py` | Fail-closed signing of passing verdicts |
| `ekido_verifier/worker.py` | The worker loop that claims tasks and returns reports |
| `tests/test_evaluate.py` | Poisoned, lazy and learning-rate-tampered candidates; wrong evaluation set; tampered reports |
| `tests/test_payout_check.py` | Forged payouts, recipients, rates, budgets and signatures; untrusted lineage and reports; fee not allowed by the spec |
| `tests/test_secure_verdict.py` | A wrong payout and an unreachable chain are refused; untrusted chains are refused |
| `tests/test_trusted_chain.py`, `test_checkpoint_download.py`, `test_identity_*.py` | Chain reads, checkpoint download names, evaluation-set identity |

## Limits

- **Failed-job refund verdicts** are signed only when the job's own final check recorded a `FAIL` report with `BELOW_ABSOLUTE_FLOOR` or `BASE_MODEL_NOT_BEATEN`, matching a quorum of signed final `FAIL` reports, with zero payouts and a full refund. With `--state-dir` / `VERIFIER_STATE_DIR` set, the verifier refuses to sign a second, different verdict for the same job or a refund for a job it already passed.
- Verifiers are run by the team in this prototype, so verification is permissioned, not trustless.
- A pass means no degradation was detected beyond the agreed margin, not that two models are identical.

## Running it in production

Set a private state folder (`--state-dir` or `VERIFIER_STATE_DIR`), keep it across restarts and back it up with the signing key. It holds the saved final reports and the record of the verdict signed for each job; the rules "one final verdict per job" and "no refund for a job this verifier passed" survive a restart only because of it. Without it both rules live in memory and are forgotten on restart: acceptable for the local demo only.

The saved final report is also sent again when the coordinator repeats the same final check (same job, checkpoint, reference, spec and policy), for example after its wait ran out while this verifier was still computing. The coordinator initially waits 30 minutes. It keeps waiting while signed reports and verifiers whose completed count rose in the last 10 minutes can still reach quorum, up to two hours by default.

When a verifier cannot evaluate a task or refuses a verdict, it sends only the job ID, kind and a fixed reason code to `POST /verifier/refusals`. This is best effort. It never casts a vote.

## Tests

They run on CPU and need `torch`, `safetensors`, `numpy`, `eth-account`, and `ekido-core` installed (matching `.github/workflows/ci.yml`). From this folder:

```bash
PYTHONPATH=.:../runtime python -m unittest discover -s tests
```

On Windows PowerShell, set `$env:PYTHONPATH = ".;..\runtime"` first. (If using a local checkout of `ekido-core`, add its `packages/ekido_core` directory to `PYTHONPATH`.)

## Checking generated rows (distillation, ticket #141)

`ekido_verifier/generated_rows.py` re-checks the `generated.jsonl` a teacher writes: schema, the recipe's label set, overlap with the customer's test inputs, copies of seeds, duplicates, and the generator's leak filters. It is pure Python and deterministic (no GPU, no model, no network), returns a verdict with reason codes, and is strict by default: one violating row fails the file. Its filters are a copy of `ekido_runtime.distill`'s, kept equal by a test, so the verifier never imports `torch`. It is not yet called by the verifier worker: that wiring waits for the distillation contract.
