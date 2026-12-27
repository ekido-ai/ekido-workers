# Signing the provider kit

For the project owner. This file is not part of the kit that providers download.

## The `allowed_signers` file

`provider-kit/allowed_signers` holds one UTF-8/ASCII line with three space-separated fields and a trailing newline:

```text
kit@ekido.xyz ssh-ed25519 <base64-public-key>
```

`<base64-public-key>` is the second field from the `.pub` file (leave off the comment at the end).

## Make the key once

Run this on a trusted personal computer, never on the website, the server, CI, or inside a repo:

```bash
ssh-keygen -t ed25519 -C "kit@ekido.xyz" -f ~/.ssh/ekido-provider-kit
```

1. Choose a strong passphrase when `ssh-keygen` asks. Never leave it empty.
2. Keep an encrypted offline backup of `~/.ssh/ekido-provider-kit`, and store the passphrase separately.
3. Read `~/.ssh/ekido-provider-kit.pub` and add `provider-kit/allowed_signers` to this repo via pull request with the single line: `kit@ekido.xyz ssh-ed25519 <base64-public-key>`. Never commit the private key.
4. Record the fingerprint from `ssh-keygen -lf ~/.ssh/ekido-provider-kit.pub` so you can publish it in release notes. Keep 2FA and branch protection enabled on `main` since `allowed_signers` is what providers trust.

## Sign a release

From the root of `ekido-workers`:

```bash
python provider-kit/build_kit.py --core /path/to/ekido-core --out /path/to/ekido-web/public
python provider-kit/sign_kit.py --key ~/.ssh/ekido-provider-kit --zip /path/to/ekido-web/public/ekido-provider-kit.zip --allowed-signers provider-kit/allowed_signers
```

`sign_kit.py` runs `ssh-keygen -Y sign` on the terminal so `ssh-keygen` prompts for the passphrase itself (the script never reads, stores or accepts a passphrase or key content on the command line), then verifies the new `ekido-provider-kit.zip.sig` against `allowed_signers`. Publish `ekido-provider-kit.zip`, `ekido-provider-kit.sha256` and `ekido-provider-kit.zip.sig` together. If you rebuild the zip, sign it again right away.

## If the key is lost or stolen

If the key is lost (no backup or forgotten passphrase):

1. Make a new Ed25519 key pair on a trusted computer.
2. Replace the line in `provider-kit/allowed_signers` on GitHub via pull request with the new public key.
3. Sign the current `ekido-provider-kit.zip` with the new key and publish the new `ekido-provider-kit.zip.sig`.
4. Announce the rotation with the new fingerprint so providers know why the key changed.

If the key is stolen or may have been exposed:

1. Immediately remove the compromised line from `provider-kit/allowed_signers` on GitHub so providers stop trusting it.
2. Check GitHub history and the website server for unauthorized changes to `allowed_signers`, `ekido-provider-kit.zip`, `ekido-provider-kit.sha256`, and `ekido-provider-kit.zip.sig`.
3. Make a new key pair on a clean, trusted computer and add only the new public key to `provider-kit/allowed_signers`.
4. Rebuild the kit from a known-good commit, sign it with the new key, and publish the new zip, `.sha256`, and `.sig` together.
5. Announce the compromise publicly right away with both the old and new fingerprints and the rotation date, and tell anyone who downloaded during the exposure window to delete it and re-download.
