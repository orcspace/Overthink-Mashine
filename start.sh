#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" == "--setup" ]]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
  (cd frontend && npm ci && npm run build)
  shift
fi
if [[ ! -x .venv/bin/python || ! -f frontend/dist/index.html ]]; then
  echo "Run ./start.sh --setup first, or follow README.md for manual setup." >&2
  exit 1
fi
exec .venv/bin/python -m overthink.cli serve "$@"
