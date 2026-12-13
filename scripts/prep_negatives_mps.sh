#!/usr/bin/env bash
# Hard negatives for Q1 (note 33), rebuilt on a local Apple-silicon GPU (MPS) after the AWS budget ran out.
# The B3 weights that mined the M2 negatives stayed on the AWS disk, so the B3 recipe is retrained first (B3s):
#   1. B3s  dense retriever, B3 recipe (msmarco-bert-base-dot-v5, listwise loss, 3 epochs); gradient checkpointing
#           on, because 36 GB of unified memory do not hold the B3 batch without it (the math is unchanged)
#   2.      B3s + BM25 top-50 of every train-split query -> cache/M2_negatives.npz
# Measured on an M4 Max: B3s 2 h 25 min (val R@10 0.571; B3 on the L4: 0.5805), negatives 10 min.
# Each step is skipped when its output exists. Usage, from the repo root:
#   nohup caffeinate -i bash scripts/prep_negatives_mps.sh > logs/prep.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
B3S=B3s_ft_msmarco_listwise
if [[ ! -e "results/$B3S.json" ]]; then
    "$PY" -m src.dense --model sentence-transformers/msmarco-bert-base-dot-v5 --mode train --epochs 3 --grad-ckpt on --prune-optim --exp-id "$B3S"
fi
if [[ ! -e cache/M2_negatives.npz ]]; then
    "$PY" -m src.rerank negatives --dense-exp "$B3S"
fi
