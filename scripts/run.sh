#!/usr/bin/env bash
# Reproduce the final submission (#44, N2) -> outputs/${STUDENT_ID}_final.csv
#
# The final pipeline uses only checkpoints whose fine-tuning data is documented and contains no Amazon data
# (bert-base-uncased, bert-large-uncased, msmarco-bert-base-dot-v5). The Qwen3-Reranker-0.6B experiments (notes 38-43)
# are not part of it: that model's published training-data list is incomplete ("etc."), see report/subs/44_N_no_qwen.md.
#
#   bash scripts/run.sh          (mode "cpu", default; about 10-15 min on a laptop CPU)
#       Recomputes every CPU stage from the 4 data files: the validation split, BM25 and the train-review route,
#       z-score fusion, T1 (CSLS -> capacity Sinkhorn), the 230-item candidate lists, and the regime-gated
#       learning-to-rank stack (route, review-time and rating features, R2 centered per query) fitted on val, then T1.
#       The outputs of the GPU-trained models are taken from git (results/cands/):
#         B3_ft_msmarco_listwise_{val,test}         dense bi-encoder top-100 lists
#         DR_B3_ft_msmarco_listwise_cos_{V1,V2s,test} dense review route (the same bi-encoder on the train reviews)
#         M4k100_ce_{val,test}, M5k100_ce_{val,test} cross-encoder logits (bert-base, bert-large), top-100
#         R2u230_r2r_{V1,V2s,test}                  review-to-review cross-encoder logits, 230-item lists
#       The result is byte-identical to submissions/N2_test_route_ltr_csls_sinkhorn.csv.
#   bash scripts/run.sh full     (about one day on one NVIDIA L4; runs on CUDA, MPS or CPU, but needs a GPU)
#       Also retrains the models from their public checkpoints (downloaded from the Hugging Face Hub):
#         sentence-transformers/msmarco-bert-base-dot-v5 -> dense bi-encoder B3 (3 epochs, ~35 min on an L4) and the
#             dense review route (~3 min),
#         bert-base-uncased -> cross-encoder M4 (3 epochs, then test top-100, ~4 h),
#         google-bert/bert-large-uncased -> cross-encoder M5 (2 epochs, then test top-100, ~10.5 h),
#         sentence-transformers/msmarco-bert-base-dot-v5 -> review-to-review cross-encoder R2 (2 epochs, then V1/V2*/test
#             lists, ~9 h on an Apple M4 Max).
#       The hard negatives of all cross-encoders come from the retrained B3 (the submitted R2 used B3s, a second
#       run of the same B3 recipe). GPU training is not bit-reproducible, so the file is close to, not identical with,
#       the submitted one (the last step reports the overlap).
#
# Everything is written under outputs/repro/<mode>/ (results, submissions, cache, checkpoints), so the tracked
# results/ and submissions/ are never modified. A finished step is skipped when run.sh is started again.
# Options (environment variables): STUDENT_ID, PYTHON (default python3), DATA_DIR (default data/project_release).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
PYTHON="${PYTHON:-python3}"
STUDENT_ID="${STUDENT_ID:-2022320102}"
MODE="${1:-cpu}"
case "$MODE" in cpu|full) ;; *) echo "usage: bash scripts/run.sh [cpu|full]" >&2; exit 2 ;; esac

REPRO="$ROOT/outputs/repro/$MODE"
export RESULTS_DIR="$REPRO/results" SUBMISSION_DIR="$REPRO/submissions" CACHE_DIR="$REPRO/cache" CKPT_DIR="$REPRO/checkpoints"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p "$RESULTS_DIR/cands" "$SUBMISSION_DIR" "$CACHE_DIR" "$CKPT_DIR"

B3=B3_ft_msmarco_listwise
DR=DR_B3_ft_msmarco_listwise_cos
FUSED=C2_test_B3_a0.2_w0.3_t4
T1=T1_test_C2_B3_a0.2_w0.3_t4_csls_sinkhorn
VAL230=C1_B3_alpha0.2_d200u30_val
TEST230=T1_test_C2_B3_a0.2_w0.3_t4_d200u30
CES=M4k100_ce,M5k100_ce
R2R=R2u230_r2r
FINAL=N2_test_route_ltr_csls_sinkhorn
T0=$SECONDS

# step <name> <output that marks the step as done> <python module and arguments...>
step() {
    local name="$1" done_file="$2"; shift 2
    if [[ -e "$done_file" ]]; then
        echo "== $name: done before (${done_file#"$ROOT"/}), skipped"
        return
    fi
    echo "== $name: $PYTHON -m $*"
    local t=$SECONDS
    "$PYTHON" -m "$@"
    echo "== $name: $(( (SECONDS - t) / 60 )) min $(( (SECONDS - t) % 60 )) s"
}

# from_git <file under results/cands/ ...>: model outputs of the submitted run (cpu mode)
from_git() {
    for f in "$@"; do cp "$ROOT/results/cands/$f" "$RESULTS_DIR/cands/$f"; done
}

echo "== mode $MODE, writing under ${REPRO#"$ROOT"/}"
"$PYTHON" -m src.repro data

step "validation split" "$RESULTS_DIR/split_val.json" src.split
"$PYTHON" -m src.repro split

# 1. first stage: dense bi-encoder + BM25 + train-review route, z-score fusion, T1, then the 230-item lists
if [[ "$MODE" == full ]]; then
    step "dense bi-encoder B3 (GPU)" "$RESULTS_DIR/cands/${B3}_test.npz" \
        src.dense --model sentence-transformers/msmarco-bert-base-dot-v5 --mode train --epochs 3 --save-test --exp-id "$B3"
else
    from_git "${B3}_val.npz" "${B3}_test.npz"
    cp "$ROOT/results/$B3.json" "$RESULTS_DIR/$B3.json"
    echo "== model outputs from git: $B3 top-100 lists"
fi
step "fusion: dense + BM25 + train-review route" "$RESULTS_DIR/cands/$FUSED.npz" src.fusion --dense "$B3" --test-variants 0.3:4
"$PYTHON" -m src.repro fusion
step "T1 on the fused lists" "$RESULTS_DIR/cands/$T1.npz" src.transductive test --cands "$FUSED" --calib C1_B3_alpha0.2
step "230-item lists (top-200 + 30 dense items)" "$RESULTS_DIR/cands/$TEST230.npz" src.deepen --depth 200 --union-dense 30

# 2. re-rankers and review features
if [[ "$MODE" == full ]]; then
    step "dense review route (GPU)" "$RESULTS_DIR/cands/${DR}_test.npz" src.dense_review --dense-exp "$B3"
    step "cross-encoder hard negatives" "$CACHE_DIR/M2_negatives.npz" src.rerank negatives --dense-exp "$B3"
    step "cross-encoder M4, bert-base (GPU)" "$RESULTS_DIR/M4_ce.json" \
        src.rerank run --exp-id M4_ce --init bert-base-uncased --epochs 3 --epoch-select val --test-depth 50
    step "cross-encoder M4, ranks 51-100 (GPU)" "$RESULTS_DIR/M4k100_ce.json" src.rerank extend --exp-id M4_ce --out-id M4k100_ce --depth 100
    step "cross-encoder M5, bert-large (GPU)" "$RESULTS_DIR/M5_ce.json" \
        src.rerank run --exp-id M5_ce --init google-bert/bert-large-uncased --epochs 2 --epoch-select val --val-depth 100 --no-test --micro-queries 1
    step "cross-encoder M5, test top-100 (GPU)" "$RESULTS_DIR/M5k100_ce.json" src.rerank extend --exp-id M5_ce --out-id M5k100_ce --depth 100
    step "review-to-review cross-encoder R2 (GPU)" "$RESULTS_DIR/$R2R.json" \
        src.r2r --micro-queries 2 --grad-ckpt --out-id "$R2R" --val-lists "$VAL230" --test-lists "$TEST230"
else
    from_git "${DR}_V1.npz" "${DR}_V2s.npz" "${DR}_test.npz" M4k100_ce_val.npz M4k100_ce_test.npz M5k100_ce_val.npz M5k100_ce_test.npz \
        "${R2R}_V1.npz" "${R2R}_V2s.npz" "${R2R}_test.npz"
    echo "== model outputs from git: $DR, M4k100_ce, M5k100_ce, $R2R"
fi
"$PYTHON" -m src.repro cands

# 3. regime-gated learning-to-rank stack on the 230-item lists (fitted on val), then T1
step "regime-gated stack, then T1" "$SUBMISSION_DIR/$FINAL.csv" \
    src.route_stack --ce "$CES" --r2r "$R2R" --lists "$VAL230,$TEST230" --tag N2 --features route,time,rating,dr,tmin,r2r \
    --regime --r2r-center

mkdir -p "$ROOT/outputs"
cp "$SUBMISSION_DIR/$FINAL.csv" "$ROOT/outputs/${STUDENT_ID}_final.csv"
"$PYTHON" -m src.repro compare "$ROOT/outputs/${STUDENT_ID}_final.csv"
echo "== wrote outputs/${STUDENT_ID}_final.csv in $(( (SECONDS - T0) / 60 )) min"
