# Ekido provider kit

Rent out an NVIDIA GPU, or a CPU, to the Ekido test network and earn test USDC for accepted work.

## What's in here

- `agent/`, `runtime/`, `core/`: the provider agent, the training runtime and the shared library. It's all plain Python source, so you can read every line.
- `setup.sh` / `setup.ps1`: these make a private environment in `.venv`, install PyTorch for your GPU (or the CPU), and download the classification model, the default language model (about 1 GB), both tokenizers and the training dataset once.
- `join.sh` / `join.ps1`: these create your provider key, register your device, and start taking work.
- `account.sh` / `account.ps1`: these print what this computer earned, or make a signed note to link this computer to your Ekido account. They never create a key or print it.

## Steps

macOS or Linux:

```bash
./setup.sh
./join.sh --coordinator wss://api.ekido.xyz/sepolia --name "My GPU" --price 0.002
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
powershell -ExecutionPolicy Bypass -File .\join.ps1 --coordinator wss://api.ekido.xyz/sepolia --name "My GPU" --price 0.002
```

The website's "Rent out your GPU" page builds the exact join command for you.

## Check that the kit is ours

The kit on the website is signed (since 29 December 2026). `ekido-provider-kit.zip.sig` is published next to the zip, and the owner's public key is in `provider-kit/allowed_signers` in this GitHub repo. Its fingerprint is `SHA256:neKh+kdt/NQZiZdCtn5oIWNOamtUSbwN6ruaY7ZAv6I`. If the signature check fails, don't run the kit.

The SHA-256 comes from the same website as the zip, so someone who can change the zip can change the hash too. The signature check uses an OpenSSH Ed25519 key (`kit@ekido.xyz`, namespace `ekido-provider-kit`) that is never on the website or the server. Always download `allowed_signers` from GitHub, not from the website, so a compromised site cannot swap the zip and the public key together.

macOS or Linux (`ssh-keygen` is preinstalled):

```bash
curl -LO https://ekido.xyz/ekido-provider-kit.zip
curl -LO https://ekido.xyz/ekido-provider-kit.zip.sig
curl -fsSLO https://raw.githubusercontent.com/ekido-ai/ekido-workers/main/provider-kit/allowed_signers
ssh-keygen -Y verify -f allowed_signers -I kit@ekido.xyz -n ekido-provider-kit -s ekido-provider-kit.zip.sig < ekido-provider-kit.zip && unzip ekido-provider-kit.zip && cd ekido-provider
```

Windows (PowerShell 5.1; `ssh-keygen` ships with Windows 10/11 OpenSSH):

```powershell
Invoke-WebRequest https://ekido.xyz/ekido-provider-kit.zip -OutFile ekido-provider-kit.zip
Invoke-WebRequest https://ekido.xyz/ekido-provider-kit.zip.sig -OutFile ekido-provider-kit.zip.sig
Invoke-WebRequest https://raw.githubusercontent.com/ekido-ai/ekido-workers/main/provider-kit/allowed_signers -OutFile allowed_signers
cmd /c "ssh-keygen -Y verify -f allowed_signers -I kit@ekido.xyz -n ekido-provider-kit -s ekido-provider-kit.zip.sig < ekido-provider-kit.zip"
if ($LASTEXITCODE -eq 0) { Expand-Archive ekido-provider-kit.zip .; cd ekido-provider } else { Write-Warning "Signature check failed. Do not use this file." }
```

Windows PowerShell 5.1 has no `<` redirection, and piping a zip file through `Get-Content` can corrupt its binary bytes and make the check fail, so the command uses `cmd /c` to pass the raw file straight to `ssh-keygen`. Download `allowed_signers` with `Invoke-WebRequest -OutFile` (do not save it with PowerShell 5.1's `Out-File`, which defaults to UTF-16 and causes `invalid line`).

A valid check exits with code `0` and prints:

```text
Good "ekido-provider-kit" signature for kit@ekido.xyz with ED25519 key SHA256:...
```

If it fails or prints `Signature verification failed` or `Could not verify signature`, do not unzip or run the kit.

## Your key and your money

- **Your key:** on first run, `join` creates a test-network wallet key at `~/.ekido/provider.key` and prints only its address. A key an earlier version made at `~/.gpuchain/provider.key` is used where it is. **Never share that file.** Anyone holding it can sign work and withdraw as you.
- **What you earn:** your price for every accepted step. Work that's refused, and steps not yet saved in a checkpoint, earn nothing.
- **Getting it out:** earnings wait in the escrow contract under your address until you call `withdraw()`. See what you're owed on the website's On-chain page.

## What you earned

Once you have joined, you can print what this computer earned as one line of JSON:

macOS or Linux:

```bash
./account.sh earnings
./account.sh link --user-id <your-account-id>
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File .\account.ps1 earnings
powershell -ExecutionPolicy Bypass -File .\account.ps1 link --user-id <your-account-id>
```

`earnings` asks the coordinator for your paid jobs, your total in paise, and where each proof is. `link` sends nothing. It prints a signed note that links this computer to one Ekido account for five minutes. Neither command creates a key or prints it.

## Your listing on-chain

When you join the public network, `join` also commits your name, price and memory in the ProviderRegistry contract on Base Sepolia, from your own wallet. After that anyone can check that the coordinator shows your terms exactly as you set them, and see you even if it stopped listing you. This needs a little Base Sepolia test ETH for gas (free from a faucet). Without it, joining still works and `join` tells you how to list later. Use `--chain none` to skip it.

## Stopping

Press Ctrl+C. The job moves to another provider from its last checkpoint, and your accepted steps up to that checkpoint are still yours.

## Safety

Only approved workloads run, and only public data is used. This kit uses process mode, where jobs run as normal processes under your user, so only join a coordinator you trust. Docker mode adds isolation: no network, a read-only root and memory limits.

This is a prototype on a test network. It's unaudited and never meant for real money.
