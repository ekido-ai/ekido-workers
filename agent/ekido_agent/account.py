"""What this computer earned, and whose it is. For the Ekido app, which runs this instead of touching the wallet key itself.

    python -m ekido_agent.account earnings                  the paid jobs, the total in paise and where each proof is, as JSON
    python -m ekido_agent.account link --user-id <id>       a signed note that this computer belongs to that Ekido account, as JSON

`link` sends nothing. The app sends the note to /v1/me/devices together with its own sign-in. The note names one account and works for
five minutes, so a copy of it is no use to anyone else. Neither command makes a key: a computer that never joined has nothing to show.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from eth_account import Account

from ekido_core.signing import sign_document

from .join import default_key_file, http_base

EARNINGS_KIND = "ekido.provider_earnings.v1"
LINK_KIND = "ekido.device_link.v1"
COORDINATOR = "https://api.ekido.xyz/sepolia"
MAX_ANSWER_BYTES = 2_000_000


def existing_key(key_file: Path | None = None) -> str:
    key = os.environ.get("PROVIDER_WALLET_KEY", "").strip()
    if key:
        return checked(key, "PROVIDER_WALLET_KEY doesn't hold a key.")
    path = key_file or default_key_file()
    if not path.is_file():
        raise SystemExit("This computer hasn't joined Ekido yet. Start earning first.")
    try:
        key = path.read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        raise SystemExit("Couldn't read this computer's key file.") from None
    if not key:
        raise SystemExit("This computer's key file is empty.")
    return checked(key, "This computer's key file doesn't hold a key.")


def checked(key: str, otherwise: str) -> str:
    try:
        Account.from_key(key)
    except Exception:  # its own message could quote the key
        raise SystemExit(otherwise) from None
    return key


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """The signed question goes to the address that was checked, and nowhere else."""

    def redirect_request(self, *args, **kwargs):
        return None


def signed(document: dict, key: str) -> dict:
    return {"document": document, "signature": sign_document(document, key)[1]}


def link_note(user_id: str, key: str, now: int | None = None) -> dict:
    """What ekido-platform's v1_my_devices.py checks. The id is written the way the server writes it, or the signature wouldn't match."""
    ts = int(time.time() if now is None else now)
    return signed({"kind": LINK_KIND, "user_id": str(uuid.UUID(user_id)), "wallet": Account.from_key(key).address, "ts": ts}, key)


def earnings(coordinator: str, key: str) -> dict:
    base = http_base(coordinator)
    parsed = urllib.parse.urlsplit(base)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if not ((scheme == "https" and host) or (scheme == "http" and host in ("127.0.0.1", "localhost", "::1"))):
        raise SystemExit("The coordinator's address must start with https://")
    question = signed({"kind": EARNINGS_KIND, "wallet": Account.from_key(key).address, "ts": int(time.time())}, key)
    request = urllib.request.Request(base + "/providers/earnings", data=json.dumps(question).encode(), method="POST", headers={"Content-Type": "application/json"})
    try:
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=30) as response:
            raw = response.read(MAX_ANSWER_BYTES + 1)
    except urllib.error.HTTPError as error:
        with error:
            raise SystemExit(f"Ekido refused the question ({error.code}).") from None
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException):
        raise SystemExit("Couldn't reach Ekido. Check the connection and try again.") from None
    if len(raw) > MAX_ANSWER_BYTES:
        raise SystemExit("Ekido's answer couldn't be read.")
    try:
        answer = json.loads(raw)
        if not isinstance(answer, dict):
            raise ValueError
        return answer
    except ValueError:
        raise SystemExit("Ekido's answer couldn't be read.") from None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--key-file", type=Path, default=None, help="Default: the key this computer joined with.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("earnings").add_argument("--coordinator", default=COORDINATOR)
    commands.add_parser("link").add_argument("--user-id", required=True, help="The account's id, from /v1/me.")
    args = parser.parse_args(argv)
    if args.command == "link":
        try:
            uuid.UUID(args.user_id)
        except ValueError:
            raise SystemExit("--user-id must be an account's id.") from None
    key = existing_key(args.key_file)
    result = link_note(args.user_id, key) if args.command == "link" else earnings(args.coordinator, key)
    print(json.dumps(result, ensure_ascii=True, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except SystemExit as stop:
        if isinstance(stop.code, str):
            print(stop.code, file=sys.stderr)
            raise SystemExit(1) from None
        raise
