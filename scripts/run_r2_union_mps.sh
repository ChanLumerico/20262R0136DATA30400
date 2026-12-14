#!/usr/bin/env bash
# R2 on the union lists (note 40): no training; the R2 weights (checkpoints/R2_r2r/final) score ranks 201-230 of the
# val and test lists that carry train reviews, after re-scoring 256 stored pairs per split as a check.
# Mac Studio (M4 Max, MPS): about 0.3 M pairs at 75 pairs/s, about 1-1.5 h.
# Needs: results/cands/R2d200_r2r_{V1,V2s,test}.npz (run_r2_deep_mps.sh) and the union lists of
# `python -m src.deepen --union-dense 30`.
# Usage, from the repo root:
#   nohup caffeinate -i bash scripts/run_r2_union_mps.sh > logs/r2_union.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.75 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
"$PY" -m src.r2r --extend-from R2d200_r2r --out-id R2u230_r2r --val-lists C1_B3_alpha0.2_d200u30_val \
    --test-lists T1_test_C2_B3_a0.2_w0.3_t4_d200u30
