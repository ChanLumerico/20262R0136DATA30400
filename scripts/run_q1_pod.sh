#!/usr/bin/env bash
# Q1: Qwen3-Reranker-0.6B fine-tuned as a cross-encoder with the M4/M5 recipe, on a rented CUDA GPU (RunPod A40).
#   1. Q1_ce      train 2 epochs (1 gold + 7 hard negatives per query, listwise softmax loss), val top-100 after every
#                 epoch, epoch kept by EPOCH_RULE; no test pass yet
#   2. gate       src.stack: test is scored only if adding Q1 to the M4 + M5 stack raises the 2-fold val R@10 by
#                 >= 0.005 (GATE_RULE, the same rule as M5 and M6)
#   3. Q1k100_ce  only if the gate passes: the selected weights score the test top-100 (19,858 x 100 pairs)
# Settings fixed before the run (note 33):
#   --max-len 768 --query-budget 384  reviews keep more room than in M4/M5 (320 of 512): M6 showed that review
#                                     tokens matter more than the tail of the item text; the item gets >= 300 tokens
#   --lr 1e-5                         half the BERT rate: the model is already a trained reranker and is adapted,
#                                     not trained from a language-model start
#   --amp-dtype fp16                  float16 autocast (with loss scaling): in bfloat16 the Qwen scores correlate only
#                                     0.956 with float32, in float16 0.99999 (CUDA check on 1,000 val pairs)
#   --micro-queries 2 --compile on --score-half on   speed only (A40, measured): torch.compile fuses the element-wise
#                                     ops (training 7.7 -> 13.6 seq/s); scoring uses a float16 copy of the weights
#                                     (39.5 -> 84 pairs/s); the loss and the 16-query steps are unchanged
# Needs: data/project_release/ (4 files), results/ (val/test candidate lists, M4k100/M5k100 val logits),
#        cache/M2_negatives.npz (hard negatives; for Q1 mined with B3s, the B3 recipe retrained on the Mac Studio).
# Each step is skipped when its output exists. Usage, from the repo root:
#   nohup bash scripts/run_q1_pod.sh > logs/q1.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 USE_HUB_KERNELS=NO
QWEN=Qwen/Qwen3-Reranker-0.6B

step() {  # step <name> <output that marks it done> <module and args...>
    local name="$1" done_file="$2"; shift 2
    if [[ -e "$done_file" ]]; then echo "== $name: done before ($done_file), skipped"; return; fi
    echo "== $name: start $(date '+%F %T')"
    local t=$SECONDS
    "$PY" -m "$@"
    echo "== $name: finished in $(( (SECONDS - t) / 60 )) min ($(date '+%F %T'))"
}

test -f cache/M2_negatives.npz || { echo "cache/M2_negatives.npz is missing" >&2; exit 1; }
step "Q1 cross-encoder (train, val top-100)" "results/Q1_ce.json" \
    src.rerank run --exp-id Q1_ce --init "$QWEN" --max-len 768 --query-budget 384 --lr 1e-5 --epochs 2 \
    --epoch-select val --val-depth 100 --no-test --micro-queries 2 --score-batch-size 64 --compile on --amp-dtype fp16 --score-half on
step "Q1 gate" "results/Q1_gate.json" src.stack --ce M4k100_ce,M5k100_ce,Q1_ce --tag Q1 --gate
if "$PY" -c "import json, sys; sys.exit(0 if json.load(open('results/Q1_gate.json'))['metrics']['gate']['pass'] else 1)"; then
    step "Q1 test top-100" "results/Q1k100_ce.json" src.rerank extend --exp-id Q1_ce --out-id Q1k100_ce --depth 100 --score-batch-size 64
else
    echo "== gate not passed: no test pass"
fi
echo "== all done $(date '+%F %T')"
