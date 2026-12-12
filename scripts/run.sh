#!/usr/bin/env bash
# Reproduce the final submission (Kaggle public Recall@10 0.78648) -> outputs/${STUDENT_ID}_final.csv
#
#   bash scripts/run.sh          (mode "cpu", default; about 5 min on a laptop CPU)
#       Recomputes every CPU stage from the 4 data files: validation split, BM25 and the train-review route,
#       z-score fusion, T1 (CSLS -> capacity Sinkhorn), the learning-to-rank stack fitted on val, and T1 again.
#       The outputs of the three GPU-trained models are taken from git: the dense bi-encoder's top-100
#       (results/cands/B3_ft_msmarco_listwise_*.npz) and the logits of the two cross-encoders
#       (results/cands/M4k100_ce_*.npz, results/cands/M5k100_ce_*.npz).
#       The result is byte-identical to submissions/M5_test_C2_ce_ltr_csls_sinkhorn.csv.
#   bash scripts/run.sh full     (about 16 h on one NVIDIA L4; runs on CUDA, MPS or CPU, but needs a GPU in practice)
#       Also retrains the three models from their public checkpoints (downloaded from the Hugging Face Hub):
#       sentence-transformers/msmarco-bert-base-dot-v5 -> dense bi-encoder B3 (3 epochs, ~35 min),
#       bert-base-uncased -> cross-encoder M4 (3 epochs with per-epoch validation, then test top-100, ~4.5 h),
#       google-bert/bert-large-uncased -> cross-encoder M5 (2 epochs with per-epoch validation, ~4.5 h, then test
#       top-100, ~6 h). GPU training is not bit-reproducible, so the file is close to, not identical with, the
#       submitted one (the last step reports the overlap).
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
export TOKENIZERS_PARALLELISM=false
mkdir -p "$RESULTS_DIR/cands" "$SUBMISSION_DIR" "$CACHE_DIR" "$CKPT_DIR"

B3=B3_ft_msmarco_listwise
FUSED=C2_test_B3_a0.2_w0.3_t4
T1=T1_test_C2_B3_a0.2_w0.3_t4_csls_sinkhorn
FINAL=M5_test_C2_ce_ltr_csls_sinkhorn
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

echo "== mode $MODE, writing under ${REPRO#"$ROOT"/}"
"$PYTHON" -m src.repro data

step "validation split" "$RESULTS_DIR/split_val.json" src.split
"$PYTHON" -m src.repro split

if [[ "$MODE" == full ]]; then
    step "dense bi-encoder B3 (GPU)" "$RESULTS_DIR/cands/${B3}_test.npz" \
        src.dense --model sentence-transformers/msmarco-bert-base-dot-v5 --mode train --epochs 3 --save-test --exp-id "$B3"
else
    for f in "${B3}_val.npz" "${B3}_test.npz" M4k100_ce_val.npz M4k100_ce_test.npz M5k100_ce_val.npz M5k100_ce_test.npz; do
        cp "$ROOT/results/cands/$f" "$RESULTS_DIR/cands/$f"
    done
    cp "$ROOT/results/$B3.json" "$RESULTS_DIR/$B3.json"
    echo "== model outputs from git: $B3 top-100 lists, M4k100_ce and M5k100_ce logits"
fi

step "fusion: dense + BM25 + train-review route" "$RESULTS_DIR/cands/$FUSED.npz" src.fusion --dense "$B3" --test-variants 0.3:4
"$PYTHON" -m src.repro fusion
step "T1 on the fused lists" "$RESULTS_DIR/cands/$T1.npz" src.transductive test --cands "$FUSED" --calib C1_B3_alpha0.2

if [[ "$MODE" == full ]]; then
    step "cross-encoder hard negatives" "$CACHE_DIR/M2_negatives.npz" src.rerank negatives --dense-exp "$B3"
    step "cross-encoder M4 (GPU)" "$RESULTS_DIR/M4_ce.json" \
        src.rerank run --exp-id M4_ce --init bert-base-uncased --epochs 3 --epoch-select val --test-depth 50
    step "cross-encoder ranks 51-100 (GPU)" "$RESULTS_DIR/M4k100_ce.json" src.rerank extend --exp-id M4_ce --out-id M4k100_ce --depth 100
    step "cross-encoder M5, bert-large (GPU)" "$RESULTS_DIR/M5_ce.json" \
        src.rerank run --exp-id M5_ce --init google-bert/bert-large-uncased --epochs 2 --epoch-select val --val-depth 100 --no-test --micro-queries 1
    step "M5 gate on val (record only)" "$RESULTS_DIR/M5_gate.json" src.stack --ce M4k100_ce,M5_ce --tag M5 --gate
    step "cross-encoder M5, test top-100 (GPU)" "$RESULTS_DIR/M5k100_ce.json" src.rerank extend --exp-id M5_ce --out-id M5k100_ce --depth 100
fi
"$PYTHON" -m src.repro cands

step "learning-to-rank stack, then T1" "$SUBMISSION_DIR/$FINAL.csv" src.stack --ce M4k100_ce,M5k100_ce --tag M5

mkdir -p "$ROOT/outputs"
cp "$SUBMISSION_DIR/$FINAL.csv" "$ROOT/outputs/${STUDENT_ID}_final.csv"
"$PYTHON" -m src.repro compare "$ROOT/outputs/${STUDENT_ID}_final.csv"
echo "== wrote outputs/${STUDENT_ID}_final.csv in $(( (SECONDS - T0) / 60 )) min"
