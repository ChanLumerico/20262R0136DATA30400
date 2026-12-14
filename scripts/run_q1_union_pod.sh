#!/usr/bin/env bash
# Q1 on the union lists (note 40), after run_q1_deep_pod.sh, on the same rented CUDA GPU (RunPod A40). No training:
# the selected Q1 weights (checkpoints/Q1_ce/final) score ranks 201-230 of the val and test lists (the 30 dense top-100
# items that the depth-200 list misses; 60,000 val pairs, about 10 min, then 595,740 test pairs, about 2 h at 84 pairs/s).
# The stored depth-200 logits are kept, after a check that the reloaded weights reproduce them. The val logits are
# written before the test pass starts (note 40: test is kept only if val gains >= 0.005 over the depth-200 stack).
# Needs: results/Q1_ce.json, results/Q1k100_ce.json, results/Q1k200_ce.json, results/cands/Q1k200_ce_{val,test}.npz and
# the union lists of `python -m src.deepen --union-dense 30`.
# Usage, from the repo root:
#   nohup bash scripts/run_q1_union_pod.sh > logs/q1_union.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 USE_HUB_KERNELS=NO
echo "== Q1 union (depth 200 + 30 dense): start $(date '+%F %T')"
"$PY" -m src.rerank extend --exp-id Q1k200_ce --out-id Q1u230_ce --depth 230 --score-batch-size 64 \
    --val-cands C1_B3_alpha0.2_d200u30_val --test-cands T1_test_C2_B3_a0.2_w0.3_t4_d200u30
echo "== all done $(date '+%F %T')"
