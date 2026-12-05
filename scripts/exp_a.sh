#!/usr/bin/env bash
# Experiment A (lexical baselines). Extra arguments are passed to src.exp_a, e.g. `bash scripts/exp_a.sh --limit 200`.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
"$PYTHON" -m src.split
"$PYTHON" -m src.exp_a "$@"
