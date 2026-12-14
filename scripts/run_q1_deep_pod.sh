#!/usr/bin/env bash
# Q1 on the depth-200 lists (note 39), after run_q1_pod.sh, on the same rented CUDA GPU (RunPod A40). No training:
# the selected Q1 weights (checkpoints/Q1_ce/final) score ranks 101-200 of the val lists (200,000 pairs, about 40 min)
# and then of the test lists (1,985,800 pairs, about 6.6 h at 84 pairs/s). The stored top-100 logits are kept, after
# a check that the reloaded weights reproduce them. The val logits are written before the test pass starts, so the
# depth-200 stack can be judged on val while test runs (note 39: test is kept only if val gains >= 0.005).
# Needs: results/Q1_ce.json, results/Q1k100_ce.json, results/cands/Q1k100_ce_{val,test}.npz and the depth-200 lists of
# `python -m src.deepen` (results/cands/C1_B3_alpha0.2_d200_val.npz, results/cands/T1_test_C2_B3_a0.2_w0.3_t4_d200.npz).
# Usage, from the repo root:
#   nohup bash scripts/run_q1_deep_pod.sh > logs/q1_deep.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 USE_HUB_KERNELS=NO
echo "== Q1 depth 200: start $(date '+%F %T')"
"$PY" -m src.rerank extend --exp-id Q1k100_ce --out-id Q1k200_ce --depth 200 --score-batch-size 64 \
    --val-cands C1_B3_alpha0.2_d200_val --test-cands T1_test_C2_B3_a0.2_w0.3_t4_d200
echo "== all done $(date '+%F %T')"
