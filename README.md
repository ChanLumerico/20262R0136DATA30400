# Which Product Are These Reviews About?

DATA304 Big Data Analysis (2026 Fall) final project. Given five reviews of the same product, retrieve the top-10 candidate product IDs from a 50,000-item catalog. Evaluated by Recall@10.

## Setup

```bash
pip install -r requirements.txt
```

Place the provided files under `data/project_release/` (or set `DATA_DIR`):

```
data/project_release/
├── catalog.json
├── train_gold.json
├── test_queries.json
└── category_taxonomy.txt
```

## Reproduce

```bash
bash scripts/run.sh          # about 3-5 min on a laptop CPU
bash scripts/run.sh full     # about 16 h on one NVIDIA L4 GPU
```

Both modes write `outputs/2022320102_final.csv`, the final submission (Kaggle public Recall@10 0.78648). Intermediate files go to `outputs/repro/<mode>/`, so the tracked `results/` and `submissions/` are never modified. A finished step is skipped when the script is started again.

- **Default mode (`cpu`)** recomputes every CPU stage from the 4 data files:
  - the validation split,
  - BM25 and the train-review route,
  - z-score fusion,
  - T1 re-ranking (CSLS, then capacity Sinkhorn),
  - the learning-to-rank stack fitted on the validation queries, and T1 again.

  It takes the outputs of the three GPU-trained models from git: the dense bi-encoder's top-100 lists (`results/cands/B3_ft_msmarco_listwise_*.npz`) and the logits of the two cross-encoders (`results/cands/M4k100_ce_*.npz`, `results/cands/M5k100_ce_*.npz`). The output is byte-identical to `submissions/M5_test_C2_ce_ltr_csls_sinkhorn.csv`.
- **`full` mode** also retrains the three models from public checkpoints, which are downloaded from the Hugging Face Hub:
  - the dense bi-encoder from `sentence-transformers/msmarco-bert-base-dot-v5`,
  - the base cross-encoder (M4) from `bert-base-uncased`,
  - the large cross-encoder (M5) from `google-bert/bert-large-uncased`.

  It runs on CUDA, MPS or CPU, but needs a GPU in practice. GPU training is not bit-reproducible, so the final step reports the overlap with the submitted file.

Checks run along the way (`src/repro.py`): the data checksums, the validation split, the chosen fusion weight, and that the regenerated candidate lists match the cross-encoder scores. Environment variables: `STUDENT_ID`, `PYTHON` (default `python3`), `DATA_DIR`.

## Repository layout

| Path | Contents |
|---|---|
| `src/common.py` | Seeding, data loading, validation split loader, result logging, submission writer |
| `src/eda.py` | Exploratory data analysis → `results/eda.json` |
| `src/split.py` | Fixed 18k/2k validation split (stratified by category) → `results/split_val.json` |
| `src/text.py` | Text cleaning (HTML, media markup) and tokenization |
| `src/metrics.py` | Recall@K and MRR@10 from ranked candidates |
| `src/lexical.py` | Sparse TF-IDF and BM25 retrievers (single-run CLI) |
| `src/exp_a.py` | Experiment A driver: lexical baselines, one variable per stage |
| `src/exp_a7.py` | Experiment A7: train reviews as item evidence (expansion / calibrated fusion) |
| `src/report_figures.py` | Builds `report/figures/*.png` from `results/*.json` |
| `src/analysis_a7.py` | Aggregate analysis of review-match scores (share of test golds that are train items) |
| `src/dense.py` | Dense bi-encoder: zero-shot retrieval and fine-tuning (model given by name; `tiny-random` for smoke tests) |
| `notebooks/aws_B_dense.ipynb` | One-click AWS run for experiment B (setup, checks, B1–B3, push) |
| `src/dense_review.py` | Dense review-to-review route: each train item represented by the embedding of its own train reviews (candidates for fusion) |
| `src/ckpt.py` | Checkpoint housekeeping: drop optimizer states of finished runs, export final weights in fp16 |
| `notebooks/aws_C3_dense_review.ipynb` | One-click AWS run: dense review route with B3, B3 retrained on all 20k (B3all), fp16 export, push |
| `src/fusion.py` | Experiment C: z-score fusion of dense, BM25 and the train-review route (runs locally on CPU) |
| `src/analysis_c.py` | Fit of Kaggle vs validation scenarios for the fusion submissions |
| `src/fusion_c3.py` | Experiment C3: adds the dense review route to the best C2 fusion (runs locally on CPU) |
| `src/transductive.py` | Experiment T1: transductive re-ranking of test candidates (CSLS hubness correction, capacity-constrained Sinkhorn) and its density-matched BM25 testbed |
| `src/rerank.py` | Experiments M2/M4/M4k100/M5: cross-encoder re-ranker (hard negatives, listwise training, per-epoch validation with a fixed epoch rule, scoring of val/test candidate lists, pilot rule for the initialization; `extend` scores deeper ranks, or a skipped test pass, with saved weights) |
| `notebooks/aws_M2_reranker.ipynb` | One-click AWS run for M2: smoke test, hard negatives, two initialization pilots, full cross-encoder, push |
| `src/stack.py` | Experiments M3/M4/M4k100/M5: learning-to-rank stack (conditional logit fitted on val) of the first-stage score and one or more cross-encoders, then T1 on test (runs locally on CPU); `--gate` decides on val whether a new cross-encoder is worth its test pass |
| `notebooks/aws_M4_reranker.ipynb` | One-click AWS run for M4: cross-encoder trained 3 epochs with per-epoch validation, test scoring of the top-50, push |
| `notebooks/aws_M4k100_extend.ipynb` | One-click AWS run for M4k100: the saved M4 weights score candidate ranks 51-100 (no training), push |
| `notebooks/aws_M5_large.ipynb` | One-click AWS run for M5: bert-large cross-encoder (2 epochs, val top-100), the val gate, and the test top-100 only if the gate passes, push |
| `notebooks/aws_M6_itemview.ipynb` | One-click AWS run for M6: bert-large cross-encoder with a 224-token review budget so that more of the item text fits, the val gate against the M4 + M5 stack, and the test top-100 only if the gate passes, push |
| `src/analysis_c3.py` | C3 diagnostics: exact duplicate reviews and truncation of review concatenations (aggregates only) |
| `src/diag_item_view.py` | M6 check (note 33): M5 vs. M6 on val by the share of the gold item text seen and by review length, and what M6 adds to the stack (aggregates only) |
| `src/cases.py` | Case candidates for the report: val query ids, ranks per stage, lengths and catalog titles by failure/success type (no review text) |
| `report/` | Per-submission notes (what, why, theory, expectation, result) and figures |
| `src/repro.py` | Checks used by `scripts/run.sh` (data checksums, split, fusion weight, candidate lists, final file) |
| `scripts/` | Entry-point shell scripts: `run.sh` (reproduction of the final submission), `exp_a.sh` |
| `notebooks/aws.ipynb` | Runner for the SageMaker notebook: sync, run, push results |
| `results/` | Metrics, configs, and logs of every run (tracked) |
| `submissions/` | Kaggle submission CSVs (tracked) |
| `llm_logs/` | All GPT-4o mini prompts and outputs, if any are used |
