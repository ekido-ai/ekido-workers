<img src="https://raw.githubusercontent.com/ekido-ai/.github/main/profile/banner.svg" alt="Ekido: train on spare GPUs, pay only for what works" width="100%">

# ekido-workers

**What runs on a provider's device: the agent, the training runtime, the quality verifier and the setup kit.**

[![CI](https://github.com/ekido-ai/ekido-workers/actions/workflows/ci.yml/badge.svg)](https://github.com/ekido-ai/ekido-workers/actions/workflows/ci.yml)
![Licence](https://img.shields.io/badge/licence-all%20rights%20reserved-131E29)
![Language](https://img.shields.io/badge/language-Python%203.12-FE5000)

Status: prototype. Verifiers are run by the team, so verification is permissioned. Chain settlement runs on Base Sepolia (testnet).

## What it does

- `agent/` connects out to `ekido-coordinator` over WebSocket (`/agent/ws`), reports device telemetry, and manages training processes or containers.
- `runtime/` executes logical-step training loops, memory probes, and `GPCK` checkpoints.
- `verifier/` re-evaluates submitted checkpoints, checks payout math, and signs EIP-712 reports.
- `provider-kit/` packages setup and join scripts so device owners can inspect what runs on their machines.

## How it fits in Ekido

```mermaid
flowchart LR
  web[ekido-web] --> platform[ekido-platform]
  platform --> coord[ekido-coordinator]
  workers[ekido-workers] <--> coord
  coord --> contracts[ekido-contracts]
  coord --> core[ekido-core]
  inference[ekido-inference] --> platform
  platform -.-> devices[ekido-devices]
  infra[ekido-infra] -.-> coord
  style workers fill:#FE5000,stroke:#131E29,color:#FFFFFF
```

| Repository | Role |
| --- | --- |
| [ekido-core](https://github.com/ekido-ai/ekido-core) | Shared Python library, API specs, schemas, and experiment records |
| [ekido-coordinator](https://github.com/ekido-ai/ekido-coordinator) | Job scheduling, recovery, checkpoints, and settlement (Python) |
| [ekido-platform](https://github.com/ekido-ai/ekido-platform) | Accounts, teams, API keys, quotes, and test-mode payments (Python) |
| [ekido-contracts](https://github.com/ekido-ai/ekido-contracts) | Escrow, provider registry, and proof anchor contracts (Solidity) |
| [ekido-inference](https://github.com/ekido-ai/ekido-inference) | Model serving gateway (Rust) |
| [ekido-devices](https://github.com/ekido-ai/ekido-devices) | Small pieces of AI work on phones, and the Windows app; early stage (Rust, Kotlin) |
| [ekido-web](https://github.com/ekido-ai/ekido-web) | Web app and in-browser PII remover (TypeScript, Rust/Wasm) |
| [ekido-infra](https://github.com/ekido-ai/ekido-infra) | Deployment configs, end-to-end tests, and operations runbook |
| [.github](https://github.com/ekido-ai/.github) | Organisation profile |

## Quick start

To join the test network with a device, use the provider kit (see [`provider-kit/README.md`](provider-kit/README.md)):

```bash
cd provider-kit
./setup.sh
./join.sh --coordinator wss://api.ekido.xyz/sepolia --name "My GPU" --price 0.002
```

On Windows, run `setup.ps1` and `join.ps1` in PowerShell.

To run a verifier process locally (requires `VERIFIER_KEY`, `VERIFIER_RPC_URL`, `VERIFIER_CHAIN_ID`, `VERIFIER_ESCROW_ADDRESS`, and `VERIFIER_STATE_DIR`):

```bash
PYTHONPATH=verifier:runtime python -m ekido_verifier.worker --coordinator http://127.0.0.1:8003 --device cpu
```

## Tests

Use Python 3.12 with dependencies matching `.github/workflows/ci.yml`:

```bash
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install safetensors numpy eth-account httpx websockets "transformers==5.25.0" "peft==0.22.0" "ekido-core @ git+https://github.com/ekido-ai/ekido-core@v0.4.7#subdirectory=packages/ekido_core"
```

Run each suite:

```bash
(cd agent    && PYTHONPATH=.:../runtime python -m unittest discover -s tests)
(cd runtime  && PYTHONPATH=.            python -m unittest discover -s tests)
(cd verifier && PYTHONPATH=.:../runtime python -m unittest discover -s tests)
```

On Windows PowerShell, separate `PYTHONPATH` entries with `;` instead of `:`.

## Layout

| Path | Contents |
| --- | --- |
| `agent/` | Provider agent and tests |
| `runtime/` | Training runtime, checkpointing, probes, and tests |
| `verifier/` | Verifier worker, evaluation, payout checks, and tests |
| `provider-kit/` | Setup, join, and signing scripts for providers |
| `docker/` | Container definitions for runtime and CPU testing |
| `docs/` | Custom workload, distillation, and export notes |
| `Dockerfile` | Verifier image pinned to `ekido-core` `v0.4.7` |

## Configuration

| Variable | Purpose |
| --- | --- |
| `VERIFIER_KEY` | Verifier signing key (testnet wallets) |
| `VERIFIER_RPC_URL` | Base Sepolia or local Anvil RPC URL |
| `VERIFIER_CHAIN_ID` | Chain ID (`84532` for Base Sepolia, `31337` for local Anvil) |
| `VERIFIER_ESCROW_ADDRESS` | Address of `GPUChainEscrow` |
| `VERIFIER_STATE_DIR` | Directory for verifier state files |

Further guides: [`provider-kit/README.md`](provider-kit/README.md), [`runtime/README.md`](runtime/README.md), and [`verifier/README.md`](verifier/README.md).

## Contributing

Open a pull request using `.github/pull_request_template.md`. The Gate workflow checks pull request reports before merge.

Merging to `main` builds `ghcr.io/ekido-ai/ekido-verifier` and does not deploy to live. Promotions are managed in [ekido-infra](https://github.com/ekido-ai/ekido-infra).

## Licence

All rights reserved. See [`LICENSE`](LICENSE).
