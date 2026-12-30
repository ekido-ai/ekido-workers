#!/usr/bin/env bash
# What this computer earned, or a signed note that it belongs to an Ekido account. Prints one line of JSON.
#   ./account.sh earnings        ./account.sh link --user-id <id>
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then echo "Run ./setup.sh first."; exit 1; fi
export PYTHONPATH="$PWD/core:$PWD/agent:$PWD/runtime"
exec .venv/bin/python -m ekido_agent.account "$@"
