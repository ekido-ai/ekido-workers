import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from eth_account import Account

from ekido_agent.account import EARNINGS_KIND, LINK_KIND, MAX_ANSWER_BYTES, earnings, existing_key, link_note
from ekido_core.signing import verify_document

TEST_KEY = "0x" + "7" * 64
TEST_WALLET = Account.from_key(TEST_KEY).address
TEST_USER_ID = "12345678-9abc-4def-8123-456789abcdef"


def _run_cli(args: list[str], env_overrides: dict[str, str | None]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for name, value in env_overrides.items():
        if value is None:
            env.pop(name, None)
        else:
            env[name] = value
    return subprocess.run(
        [sys.executable, "-m", "ekido_agent.account", *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def _start_server(mode: dict[str, object]) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

        def do_POST(self) -> None:
            if self.path != "/providers/earnings":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            document = body["document"]
            signature = body["signature"]
            mode["last_document"] = document
            status = mode.get("status", 200)
            if status != 200:
                self.send_response(int(status))
                self.end_headers()
                self.wfile.write(b'{"error":"refused"}')
                return
            if mode.get("moved"):
                self.send_response(307)
                self.send_header("Location", str(mode["moved"]))
                self.end_headers()
                return
            if mode.get("not_an_object"):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"[]")
                return
            if mode.get("broken_json"):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"{not-valid-json")
                return
            if mode.get("oversized"):
                payload = b'{"data":"' + b"x" * (MAX_ANSWER_BYTES + 10) + b'"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)
                return
            if (
                document.get("kind") != EARNINGS_KIND
                or not verify_document(document, signature, document.get("wallet", ""))
            ):
                self.send_response(401)
                self.end_headers()
                return
            payload = json.dumps({"wallet": document["wallet"], "total_paise": 2500, "jobs": []}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}"


class AccountTest(unittest.TestCase):
    def test_the_link_note_verifies_and_has_exact_four_fields(self):
        note = link_note(TEST_USER_ID, TEST_KEY, now=1_800_000_000)
        document = note["document"]
        self.assertEqual(set(document.keys()), {"kind", "user_id", "wallet", "ts"})
        self.assertEqual(document["kind"], LINK_KIND)
        self.assertEqual(document["user_id"], TEST_USER_ID)
        self.assertEqual(document["wallet"], TEST_WALLET)
        self.assertEqual(document["ts"], 1_800_000_000)
        self.assertTrue(verify_document(document, note["signature"], TEST_WALLET))

    def test_zero_timestamp_is_preserved(self):
        note = link_note(TEST_USER_ID, TEST_KEY, now=0)
        self.assertEqual(note["document"]["ts"], 0)

    def test_an_uppercase_user_id_is_written_in_lowercase(self):
        note = link_note(TEST_USER_ID.upper(), TEST_KEY, now=1_800_000_000)
        self.assertEqual(note["document"]["user_id"], TEST_USER_ID)
        self.assertTrue(verify_document(note["document"], note["signature"], TEST_WALLET))

    def test_a_bad_user_id_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            key_path = Path(tmp) / "provider.key"
            key_path.write_text(TEST_KEY, encoding="utf-8")
            result = _run_cli(
                ["--key-file", str(key_path), "link", "--user-id", "not-a-uuid"],
                {"PROVIDER_WALLET_KEY": None},
            )
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, "")
            self.assertIn("--user-id", result.stderr)
            self.assertNotIn(TEST_KEY, result.stdout + result.stderr)

    def test_missing_key_exits_with_one_and_creates_no_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            key_path = Path(tmp) / "nested" / "provider.key"
            result = _run_cli(
                ["--key-file", str(key_path), "link", "--user-id", TEST_USER_ID],
                {"PROVIDER_WALLET_KEY": None},
            )
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, "")
            self.assertIn("hasn't joined", result.stderr)
            self.assertFalse(key_path.exists())
            self.assertFalse(key_path.parent.exists())

    def test_empty_key_file_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            key_path = Path(tmp) / "provider.key"
            key_path.write_text("   \n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("PROVIDER_WALLET_KEY", None)
                with self.assertRaises(SystemExit) as stop:
                    existing_key(key_path)
            self.assertIn("empty", str(stop.exception))

    def test_earnings_checks_signature_and_handles_server_failures(self):
        mode: dict[str, object] = {}
        server, base = _start_server(mode)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        data = earnings(base, TEST_KEY)
        self.assertEqual(data, {"wallet": TEST_WALLET, "total_paise": 2500, "jobs": []})
        self.assertEqual(mode["last_document"]["kind"], EARNINGS_KIND)

        for status in (401, 500):
            with self.subTest(status=status):
                mode.clear()
                mode["status"] = status
                with self.assertRaises(SystemExit) as stop:
                    earnings(base, TEST_KEY)
                self.assertIn(str(status), str(stop.exception))
                self.assertNotIn(TEST_KEY, str(stop.exception))

        mode.clear()
        mode["broken_json"] = True
        with self.assertRaises(SystemExit) as stop:
            earnings(base, TEST_KEY)
        self.assertIn("couldn't be read", str(stop.exception))

        mode.clear()
        mode["oversized"] = True
        with self.assertRaises(SystemExit) as stop:
            earnings(base, TEST_KEY)
        self.assertIn("couldn't be read", str(stop.exception))

    def test_the_signed_question_never_follows_a_redirect(self):
        elsewhere: dict[str, object] = {}
        other, other_base = _start_server(elsewhere)
        server, base = _start_server({"moved": f"{other_base}/providers/earnings"})
        for running in (other, server):
            self.addCleanup(running.server_close)
            self.addCleanup(running.shutdown)
        with self.assertRaisesRegex(SystemExit, "307"):
            earnings(base, TEST_KEY)
        self.assertNotIn("last_document", elsewhere)

    def test_an_answer_that_is_not_an_object_is_refused(self):
        server, base = _start_server({"not_an_object": True})
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with self.assertRaisesRegex(SystemExit, "couldn't be read"):
            earnings(base, TEST_KEY)

    def test_a_file_that_holds_no_key_is_refused_without_quoting_it(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PROVIDER_WALLET_KEY", None)
            key_path = Path(tmp) / "provider.key"
            key_path.write_text("0xsecret-but-not-a-key", encoding="utf-8")
            with self.assertRaises(SystemExit) as stop:
                existing_key(key_path)
            self.assertNotIn("secret", str(stop.exception))

    def test_a_wrong_key_in_the_environment_is_refused_without_quoting_it(self):
        with patch.dict(os.environ, {"PROVIDER_WALLET_KEY": "0xsecret-but-not-a-key"}):
            with self.assertRaises(SystemExit) as stop:
                existing_key()
            self.assertNotIn("secret", str(stop.exception))
        with patch.dict(os.environ, {"PROVIDER_WALLET_KEY": TEST_KEY}):
            self.assertEqual(existing_key(), TEST_KEY)

    def test_earnings_when_server_is_switched_off(self):
        server, base = _start_server({})
        server.shutdown()
        server.server_close()
        with self.assertRaises(SystemExit) as stop:
            earnings(base, TEST_KEY)
        self.assertIn("Couldn't reach", str(stop.exception))
        self.assertNotIn(TEST_KEY, str(stop.exception))

    def test_non_local_http_address_is_refused_before_any_call(self):
        bad_addresses = [
            "http://example.com",
            "ws://example.com:8000",
            "http://127.0.0.1.evil.example",
            "http://localhost.evil.example",
            "http://127.0.0.1@evil.example",
            "http://localhost@evil.example",
            "https://",
        ]
        with patch("ekido_agent.account.urllib.request.build_opener") as opener:
            for address in bad_addresses:
                with self.subTest(address=address), self.assertRaises(SystemExit):
                    earnings(address, TEST_KEY)
            opener.assert_not_called()

    def test_cli_prints_one_line_of_json_and_never_prints_the_key(self):
        server, base = _start_server({})
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        with tempfile.TemporaryDirectory() as tmp:
            key_path = Path(tmp) / "provider.key"
            key_path.write_text(TEST_KEY, encoding="utf-8")

            link_res = _run_cli(
                ["--key-file", str(key_path), "link", "--user-id", TEST_USER_ID.upper()],
                {"PROVIDER_WALLET_KEY": None},
            )
            self.assertEqual(link_res.returncode, 0, msg=link_res.stderr)
            self.assertEqual(link_res.stderr, "")
            self.assertEqual(len(link_res.stdout.splitlines()), 1)
            self.assertNotIn(TEST_KEY, link_res.stdout + link_res.stderr)
            parsed_link = json.loads(link_res.stdout)
            self.assertEqual(parsed_link["document"]["user_id"], TEST_USER_ID)
            self.assertEqual(set(parsed_link["document"].keys()), {"kind", "user_id", "wallet", "ts"})

            earn_res = _run_cli(
                ["--key-file", str(key_path), "earnings", "--coordinator", base],
                {"PROVIDER_WALLET_KEY": None},
            )
            self.assertEqual(earn_res.returncode, 0, msg=earn_res.stderr)
            self.assertEqual(earn_res.stderr, "")
            self.assertEqual(len(earn_res.stdout.splitlines()), 1)
            self.assertNotIn(TEST_KEY, earn_res.stdout + earn_res.stderr)
            self.assertEqual(json.loads(earn_res.stdout)["total_paise"], 2500)


if __name__ == "__main__":
    unittest.main()
