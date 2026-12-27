# ekido-workers

## What it is

The software providers run on their own devices: the device **agent** (`agent/`), the training **runtime** (`runtime/`), the quality **verifier** (`verifier/`), and the **provider kit** (`provider-kit/`). Public so anyone lending a device can read exactly what runs on it.

## How it fits with the other repos

- [ekido-core](https://github.com/ekido-ai/ekido-core): shared library (`ekido-core`), API contract, design docs, and evidence. `Dockerfile` pins `v0.4.7`; `.github/workflows/ci.yml` still pins `v0.4.6`.
- [ekido-coordinator](https://github.com/ekido-ai/ekido-coordinator) (Python, port 8003): agents connect out over WebSocket (`/agent/ws`); verifiers pull evaluation tasks with a lease.
- [ekido-contracts](https://github.com/ekido-ai/ekido-contracts) (Solidity): Base Sepolia escrow and `ProviderRegistry` contracts.
- [ekido-infra](https://github.com/ekido-ai/ekido-infra): runs two verifiers (`ekido-verifier@1`, `@2`) and `ekido-smoke-provider` on the live server.

## How to run it on your own computer

To join the hosted test network with a GPU or CPU, use the provider kit (see [provider-kit/README.md](provider-kit/README.md)):

```bash
cd provider-kit
./setup.sh
./join.sh --coordinator wss://api.ekido.xyz/sepolia --name "My GPU" --price 0.002
```

On Windows, run `setup.ps1` and `join.ps1` with PowerShell. To run a verifier directly (with `ekido-core`, `verifier`, and `runtime` on `PYTHONPATH`, plus `VERIFIER_KEY`, `VERIFIER_RPC_URL`, `VERIFIER_CHAIN_ID`, `VERIFIER_ESCROW_ADDRESS`, and `VERIFIER_STATE_DIR`):

```bash
python -m ekido_verifier.worker --coordinator http://127.0.0.1:8003 --device cpu
```

## How to test it

Matches `.github/workflows/ci.yml` (requires Python 3.12, CPU `torch`, `safetensors`, `numpy`, `eth-account`, `httpx`, `websockets`, `transformers==5.23.0`, `peft==0.22.0`, and `ekido-core`):

```bash
(cd agent    && PYTHONPATH=.:../runtime python -m unittest discover -s tests)
(cd runtime  && PYTHONPATH=.            python -m unittest discover -s tests)
(cd verifier && PYTHONPATH=.:../runtime python -m unittest discover -s tests)
```

On Windows PowerShell, set `$env:PYTHONPATH` with `;` instead of `:`.

## How it is built and deployed

- `Dockerfile` installs `ekido-core` at `v0.4.7` and pinned dependencies from `image-constraints.txt` into a Python 3.12 CPU image running `ekido_verifier.worker` as UID `10001`.
- Pull requests run a smoke build. Pushes to `main` build, test and publish `ghcr.io/ekido-ai/ekido-verifier:<full-commit-sha>` via `.github/workflows/image.yml`.
- **Live is not on Kubernetes yet.** The live server at `https://ekido.xyz` runs systemd services (`ekido-verifier@1`, `ekido-verifier@2`, `ekido-smoke-provider`) deployed from the exact commit in `ekido-infra/deploy.live.json`. A merge to `main` does not reach live; use `python tools/promote.py` in `ekido-infra` to prepare a promotion pull request, and revert it to roll back. `ekido-infra/k8s` holds the Kubernetes manifests.

## Where to read more

- [provider-kit/README.md](provider-kit/README.md): onboarding, wallet keys, and safety notes.
- [runtime/README.md](runtime/README.md): logical steps, GPCK/1 checkpoints, probes, and standalone LLM tools.
- [verifier/README.md](verifier/README.md): evaluation, payout checks, state directory, and generated-row checks.
- [runtime/README-distill-gen.md](runtime/README-distill-gen.md) and [docs/distill-gen-risks.md](docs/distill-gen-risks.md): distillation generation notes.
- [runtime/README-q8-export.md](runtime/README-q8-export.md) and [docs/q8-export-risks.md](docs/q8-export-risks.md): Q8 export notes.
- Shared docs live in [ekido-core](https://github.com/ekido-ai/ekido-core): [docs/custom-workloads.md](docs/custom-workloads.md), [docs/second-gpu-provider.md](docs/second-gpu-provider.md).

Every change is a squash-merged pull request using the PR template; the **Gate** check enforces it. Test networks only (Base Sepolia, Razorpay test mode). Licence: all rights reserved (see [LICENSE](LICENSE)).
