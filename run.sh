#!/usr/bin/env bash
# Sobe o cortai em localhost:8000
set -euo pipefail
cd "$(dirname "$0")"
exec .venv/bin/uvicorn app.main:app --port 8000 "$@"
