#!/usr/bin/env bash
# R2: review-to-review cross-encoder (src/r2r.py) on an Apple-silicon Mac (MPS), measured on the Mac Studio (M4 Max, 36 GB):
# training 23 seq/s (2 epochs x 18,000 queries x 8 pairs, about 3.5 h), scoring 75 pairs/s (val 180k + test 852k pairs,
# about 3.4 h). The MPS memory cap keeps the run out of swap (0.5 ran out of memory; 0.75 used about 62% of the RAM).
# Needs: data/project_release/, results/split_val.json, results/cands/M4k100_ce_{val,test}.npz, cache/M2_negatives.npz
# and the msmarco-bert-base-dot-v5 weights. Usage, from the repo root:
#   nohup caffeinate -i bash scripts/run_r2_mps.sh > logs/r2.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.75 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
"$PY" -m src.r2r
