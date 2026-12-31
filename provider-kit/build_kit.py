"""Builds the provider kit zip and its SHA-256 file.

Only the agent, runtime, verifier and core sources go in, without tests or caches, plus the scripts in this
folder. Refuses to build if anything key-like would go in, and normalizes text line endings, order,
dates and file modes so the same inputs give the same bytes on Windows and Linux.
"""
import argparse
import hashlib
import re
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ZIP_NAME = "ekido-provider-kit.zip"
SHA_NAME = "ekido-provider-kit.sha256"
SCRIPTS = ["README.md", "requirements.txt", "setup.sh", "setup.ps1", "join.sh", "join.ps1", "account.sh", "account.ps1"]
SKIP_PARTS = {"__pycache__", "tests", ".pytest_cache"}
SKIP_SUFFIX = {".pyc"}
TEXT_SUFFIX = {".py", ".sh", ".ps1", ".md", ".txt", ".json", ".toml", ".yaml", ".yml", ".cfg", ".ini"}
KEY_SUFFIX = {".key", ".pem", ".env", ".p12", ".pfx", ".ppk", ".jks", ".keystore", ".asc", ".gpg"}
KEY_NAMES = ("id_rsa", "id_ed25519", "id_ecdsa", "id_dsa")
KEY_HEADER = re.compile(rb"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
STAMP = (2026, 11, 9, 0, 0, 0)


def core_source(core: Path) -> Path:
    """Finds the ekido_core package folder inside a repo checkout or direct package path."""
    nested = core / "packages" / "ekido_core" / "ekido_core"
    if nested.is_dir():
        return nested
    if core.is_dir() and core.name == "ekido_core" and (core / "__init__.py").is_file():
        return core
    raise ValueError(f"Could not find ekido_core package under {core}")


def is_key_like(path: Path, data: bytes) -> str | None:
    """Returns a short reason if a file looks like a key or secret, otherwise None."""
    name = path.name.lower()
    suffix = path.suffix.lower()
    if suffix in KEY_SUFFIX:
        return f"disallowed suffix {path.suffix}"
    if name == ".env" or name.startswith(".env."):
        return "environment file"
    if any(name == k or name.startswith((f"{k}.", f"{k}_", f"{k}-")) for k in KEY_NAMES):
        return "SSH key name"
    if KEY_HEADER.search(data):
        return "private key header"
    return None


def _normalize(path: Path, data: bytes) -> bytes:
    if path.suffix.lower() in TEXT_SUFFIX:
        return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return data


def add(z: zipfile.ZipFile, name: str, data: bytes, mode: int) -> None:
    """Adds one entry with fixed Unix metadata so builds match across OSes."""
    info = zipfile.ZipInfo(f"ekido-provider/{name}", date_time=STAMP)
    info.create_system = 3
    info.create_version = 20
    info.extract_version = 20
    info.flag_bits = 0
    info.external_attr = mode << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def build_kit(core: Path, out: Path, repo: Path = REPO, scripts_dir: Path = HERE) -> tuple[Path, str]:
    """Builds ekido-provider-kit.zip and ekido-provider-kit.sha256 in out."""
    trees = {
        "core": core_source(core),
        "agent": repo / "agent" / "ekido_agent",
        "runtime": repo / "runtime" / "ekido_runtime",
        "verifier": repo / "verifier" / "ekido_verifier",
    }
    for top, src in trees.items():
        if not src.is_dir():
            raise ValueError(f"Missing {top} source folder: {src}")

    # Collect and validate everything before writing so a refused build leaves out untouched.
    entries: list[tuple[str, bytes, int]] = []
    for name in SCRIPTS:
        path = scripts_dir / name
        if path.is_symlink():
            raise ValueError(f"Refusing to pack symlink: {path}")
        data = path.read_bytes()
        reason = is_key_like(path, data)
        if reason:
            raise ValueError(f"Refusing to build kit: {path} looks key-like ({reason})")
        entries.append((name, _normalize(path, data), 0o755 if name.endswith(".sh") else 0o644))

    for top, src in trees.items():
        for path in sorted(src.rglob("*"), key=lambda p: p.relative_to(src).as_posix()):
            rel = path.relative_to(src)
            if path.is_dir() or SKIP_PARTS & set(rel.parts) or path.suffix.lower() in SKIP_SUFFIX:
                continue
            if path.is_symlink():
                raise ValueError(f"Refusing to pack symlink: {path}")
            data = path.read_bytes()
            reason = is_key_like(path, data)
            if reason:
                raise ValueError(f"Refusing to build kit: {path} looks key-like ({reason})")
            entries.append((f"{top}/{src.name}/{rel.as_posix()}", _normalize(path, data), 0o644))

    out.mkdir(parents=True, exist_ok=True)
    zip_path = out / ZIP_NAME
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, data, mode in entries:
            add(z, name, data, mode)
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    (out / SHA_NAME).write_text(f"{digest}  {ZIP_NAME}\n", encoding="utf-8", newline="\n")
    return zip_path, digest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Ekido provider kit zip and SHA-256 file.")
    parser.add_argument("--core", required=True, type=Path, help="Path to ekido-core repo or packages/ekido_core/ekido_core")
    parser.add_argument("--out", required=True, type=Path, help="Output folder for the zip and SHA-256 file")
    args = parser.parse_args()
    try:
        zip_path, digest = build_kit(args.core, args.out)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    with zipfile.ZipFile(zip_path) as z:
        print(f"{len(z.namelist())} files, {zip_path.stat().st_size / 1024:.0f} KB, sha256 {digest}")
    if (args.out / f"{ZIP_NAME}.sig").exists():
        print(f"Note: {ZIP_NAME}.sig already exists in {args.out}; re-sign the rebuilt zip before publishing.")


if __name__ == "__main__":
    main()
