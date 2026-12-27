"""Signs ekido-provider-kit.zip with an OpenSSH Ed25519 key and checks its own signature.

ssh-keygen asks for the key's passphrase directly on the terminal. This script never reads,
stores or accepts a passphrase or key material on the command line.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

NAMESPACE = "ekido-provider-kit"
SIGNER_IDENTITY = "kit@ekido.xyz"
DEFAULT_ZIP = "ekido-provider-kit.zip"


def format_allowed_signers_line(pub_line: str, identity: str = SIGNER_IDENTITY) -> str:
    """Formats one OpenSSH allowed_signers line: '<identity> ssh-ed25519 <base64-key>'."""
    parts = pub_line.strip().split()
    if len(parts) < 2 or parts[0] != "ssh-ed25519":
        raise ValueError("Expected an OpenSSH Ed25519 public key line (ssh-ed25519 ...).")
    return f"{identity} {parts[0]} {parts[1]}\n"


def _ssh_keygen() -> str:
    exe = shutil.which("ssh-keygen")
    if not exe:
        raise FileNotFoundError("ssh-keygen was not found on PATH.")
    return exe


def verify_signature(
    zip_path: Path,
    sig_path: Path,
    allowed_signers: Path,
    identity: str = SIGNER_IDENTITY,
    namespace: str = NAMESPACE,
) -> subprocess.CompletedProcess[str]:
    """Verifies sig_path against zip_path by sending raw file bytes to ssh-keygen stdin."""
    exe = _ssh_keygen()
    with zip_path.open("rb") as data:
        return subprocess.run(
            [exe, "-Y", "verify", "-f", str(allowed_signers), "-I", identity, "-n", namespace, "-s", str(sig_path)],
            stdin=data,
            capture_output=True,
            text=True,
            check=False,
        )


def sign_kit(
    key_path: Path,
    zip_path: Path,
    pub_path: Path | None = None,
    allowed_signers: Path | None = None,
) -> Path:
    """Signs zip_path with key_path (writing <zip>.sig) and verifies the signature."""
    exe = _ssh_keygen()
    if not key_path.is_file():
        raise FileNotFoundError(f"Private key file not found: {key_path}")
    if not zip_path.is_file():
        raise FileNotFoundError(f"Zip file not found: {zip_path}")

    sig_path = zip_path.with_name(f"{zip_path.name}.sig")
    if allowed_signers is not None:
        if not allowed_signers.is_file():
            raise FileNotFoundError(f"allowed_signers file not found: {allowed_signers}")
        allowed_line = None
    else:
        check_pub = pub_path if pub_path is not None else Path(f"{key_path}.pub")
        if not check_pub.is_file():
            raise FileNotFoundError(f"Public key file not found: {check_pub} (pass --pub or --allowed-signers)")
        allowed_line = format_allowed_signers_line(check_pub.read_text(encoding="utf-8"))

    # Inherit stdin/stdout/stderr so ssh-keygen prompts for the passphrase directly on the terminal.
    res = subprocess.run([exe, "-Y", "sign", "-f", str(key_path), "-n", NAMESPACE, str(zip_path)], check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ssh-keygen -Y sign failed with exit code {res.returncode}.")
    if not sig_path.is_file():
        raise RuntimeError(f"Expected signature file was not created: {sig_path}")

    def _check(signers_file: Path) -> None:
        ver = verify_signature(zip_path, sig_path, signers_file)
        if ver.stdout:
            print(ver.stdout, end="")
        if ver.stderr:
            print(ver.stderr, end="", file=sys.stderr)
        if ver.returncode != 0:
            sig_path.unlink(missing_ok=True)  # never leave a signature that does not verify
            raise RuntimeError(f"Signature self-check failed with exit code {ver.returncode}.")

    if allowed_signers is not None:
        _check(allowed_signers)
    else:
        assert allowed_line is not None
        with tempfile.TemporaryDirectory() as tmp:
            tmp_signers = Path(tmp) / "allowed_signers"
            tmp_signers.write_text(allowed_line, encoding="utf-8", newline="\n")
            _check(tmp_signers)
    return sig_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sign ekido-provider-kit.zip with OpenSSH (ssh-keygen -Y sign) and verify the result."
    )
    parser.add_argument("--key", required=True, type=Path, help="Path to the OpenSSH Ed25519 private key file")
    parser.add_argument("--zip", default=Path(DEFAULT_ZIP), type=Path, help=f"Zip file to sign (default: {DEFAULT_ZIP})")
    parser.add_argument("--pub", type=Path, help="Matching public key file (default: <key>.pub)")
    parser.add_argument("--allowed-signers", type=Path, help="Verify against this allowed_signers file instead of --pub")
    args = parser.parse_args()
    try:
        sig_path = sign_kit(args.key, args.zip, pub_path=args.pub, allowed_signers=args.allowed_signers)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Wrote and verified {sig_path}")


if __name__ == "__main__":
    main()
