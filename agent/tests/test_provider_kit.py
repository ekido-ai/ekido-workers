"""Tests for provider-kit/build_kit.py and provider-kit/sign_kit.py."""
import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parents[2] / "provider-kit"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, KIT_DIR / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


build_kit = _load("build_kit")
sign_kit = _load("sign_kit")

HAS_SSH_KEYGEN = shutil.which("ssh-keygen") is not None


def _make_fake_sources(root: Path, crlf: bool = False) -> tuple[Path, Path, Path]:
    """Creates minimal fake core, repo and script trees for deterministic build tests."""
    nl = b"\r\n" if crlf else b"\n"
    core = root / "core"
    core_pkg = core / "packages" / "ekido_core" / "ekido_core"
    repo = root / "repo"
    agent_pkg = repo / "agent" / "ekido_agent"
    runtime_pkg = repo / "runtime" / "ekido_runtime"
    verifier_pkg = repo / "verifier" / "ekido_verifier"
    scripts = root / "scripts"
    for d in (core_pkg, agent_pkg, runtime_pkg, verifier_pkg, scripts):
        d.mkdir(parents=True)
    for d, mod in ((core_pkg, "core"), (agent_pkg, "agent"), (runtime_pkg, "runtime"), (verifier_pkg, "verifier")):
        (d / "__init__.py").write_bytes(f'NAME = "{mod}"'.encode() + nl)
        (d / "mod.py").write_bytes(b"def f():" + nl + b"    return 1" + nl)
    # Caches and tests must be skipped, not included or treated as key-like.
    (agent_pkg / "__pycache__").mkdir()
    (agent_pkg / "__pycache__" / "mod.cpython-312.pyc").write_bytes(b"pyc")
    (agent_pkg / "tests").mkdir()
    (agent_pkg / "tests" / "test_x.py").write_bytes(b"pass" + nl)
    (agent_pkg / "stale.pyc").write_bytes(b"pyc")
    for name in build_kit.SCRIPTS:
        content = b"#!/usr/bin/env bash" + nl + b"echo ok" + nl if name.endswith(".sh") else b"ok" + nl
        (scripts / name).write_bytes(content)
    return core, repo, scripts


class BuildKitTests(unittest.TestCase):
    def test_two_builds_are_identical_and_line_ending_normalized(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            core_lf, repo_lf, scripts_lf = _make_fake_sources(root / "lf", crlf=False)
            core_crlf, repo_crlf, scripts_crlf = _make_fake_sources(root / "crlf", crlf=True)

            out1 = root / "out1"
            out2 = root / "out2"
            out_crlf = root / "out_crlf"
            zip1, sha1 = build_kit.build_kit(core_lf, out1, repo=repo_lf, scripts_dir=scripts_lf)
            zip2, sha2 = build_kit.build_kit(core_lf, out2, repo=repo_lf, scripts_dir=scripts_lf)
            zip_crlf, sha_crlf = build_kit.build_kit(core_crlf, out_crlf, repo=repo_crlf, scripts_dir=scripts_crlf)

            self.assertEqual(sha1, sha2)
            self.assertEqual(sha1, sha_crlf)
            self.assertEqual(zip1.read_bytes(), zip2.read_bytes())
            self.assertEqual(zip1.read_bytes(), zip_crlf.read_bytes())
            self.assertEqual((out1 / build_kit.SHA_NAME).read_bytes(), (out2 / build_kit.SHA_NAME).read_bytes())

            with zipfile.ZipFile(zip1) as z:
                names = z.namelist()
                self.assertIn("ekido-provider/verifier/ekido_verifier/mod.py", names)
                self.assertFalse(any("__pycache__" in n or "/tests/" in n or n.endswith(".pyc") for n in names))
                for info in z.infolist():
                    self.assertEqual(info.create_system, 3)
                    self.assertEqual(info.date_time, build_kit.STAMP)
                    self.assertNotIn(b"\r", z.read(info.filename))
                    expected_mode = 0o755 if info.filename.endswith(".sh") else 0o644
                    self.assertEqual(info.external_attr >> 16, expected_mode)

    def test_accepts_direct_ekido_core_package_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            core, repo, scripts = _make_fake_sources(root)
            out1 = root / "out1"
            out2 = root / "out2"
            zip1, _ = build_kit.build_kit(core, out1, repo=repo, scripts_dir=scripts)
            zip2, _ = build_kit.build_kit(core / "packages" / "ekido_core" / "ekido_core", out2, repo=repo, scripts_dir=scripts)
            self.assertEqual(zip1.read_bytes(), zip2.read_bytes())

    def test_refuses_key_like_files(self):
        cases = [
            ("provider.key", b"0x1234"),
            ("cert.pem", b"data"),
            (".env", b"SECRET=1"),
            (".env.local", b"SECRET=1"),
            ("id_ed25519", b"data"),
            ("id_ed25519.pub", b"ssh-ed25519 AAAA test"),
            ("embedded.py", b'KEY = """-----BEGIN OPENSSH PRIVATE KEY-----\nabc"""\n'),
        ]
        for filename, content in cases:
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                core, repo, scripts = _make_fake_sources(root)
                (repo / "agent" / "ekido_agent" / filename).write_bytes(content)
                out = root / "out"
                with self.assertRaises(ValueError):
                    build_kit.build_kit(core, out, repo=repo, scripts_dir=scripts)
                self.assertFalse((out / build_kit.ZIP_NAME).exists())

    def test_sign_kit_cli_has_no_passphrase_flag(self):
        res = subprocess.run(
            [sys.executable, str(KIT_DIR / "sign_kit.py"), "--key", "x", "--passphrase", "secret"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("unrecognized arguments", res.stderr)


@unittest.skipUnless(HAS_SSH_KEYGEN, "ssh-keygen is not installed")
class SignKitTests(unittest.TestCase):
    def _keygen(self, key_path: Path) -> Path:
        exe = shutil.which("ssh-keygen")
        assert exe
        subprocess.run(
            [exe, "-q", "-t", "ed25519", "-N", "", "-C", sign_kit.SIGNER_IDENTITY, "-f", str(key_path)],
            check=True,
        )
        return Path(f"{key_path}.pub")

    def _allowed(self, path: Path, pub_path: Path) -> Path:
        line = sign_kit.format_allowed_signers_line(pub_path.read_text(encoding="utf-8"))
        path.write_text(line, encoding="utf-8", newline="\n")
        return path

    def test_good_signature_and_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            core, repo, scripts = _make_fake_sources(root)
            zip_path, _ = build_kit.build_kit(core, root / "out", repo=repo, scripts_dir=scripts)

            key = root / "kit_key"
            pub = self._keygen(key)
            allowed = self._allowed(root / "allowed_signers", pub)

            other_key = root / "other_key"
            other_pub = self._keygen(other_key)
            other_allowed = self._allowed(root / "other_allowed_signers", other_pub)

            sig_path = sign_kit.sign_kit(key, zip_path, allowed_signers=allowed)
            self.assertEqual(sig_path.name, f"{build_kit.ZIP_NAME}.sig")
            self.assertTrue(sig_path.is_file())

            good = sign_kit.verify_signature(zip_path, sig_path, allowed)
            self.assertEqual(good.returncode, 0, msg=good.stdout + good.stderr)
            self.assertIn(f'Good "{sign_kit.NAMESPACE}" signature for {sign_kit.SIGNER_IDENTITY}', good.stdout)

            # One changed byte in the zip must fail.
            raw = bytearray(zip_path.read_bytes())
            raw[len(raw) // 2] ^= 1
            tampered = root / "tampered.zip"
            tampered.write_bytes(bytes(raw))
            bad_byte = sign_kit.verify_signature(tampered, sig_path, allowed)
            self.assertNotEqual(bad_byte.returncode, 0)

            # A signature made by another key must fail.
            wrong_key = sign_kit.verify_signature(zip_path, sig_path, other_allowed)
            self.assertNotEqual(wrong_key.returncode, 0)

            # A wrong namespace must fail.
            wrong_ns = sign_kit.verify_signature(zip_path, sig_path, allowed, namespace="wrong-namespace")
            self.assertNotEqual(wrong_ns.returncode, 0)

    def test_format_allowed_signers_line_rejects_non_ed25519(self):
        with self.assertRaises(ValueError):
            sign_kit.format_allowed_signers_line("ssh-rsa AAAA comment")


if __name__ == "__main__":
    unittest.main()
