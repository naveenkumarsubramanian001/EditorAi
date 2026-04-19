#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=.
uvicorn image_editor_ai.api.server:app --host 0.0.0.0 --port 8000 --reload --log-level info
