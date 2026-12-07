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

To be filled in: `bash scripts/run.sh` will run the full pipeline and write `outputs/studentID_final.csv`.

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
| `src/rerank.py` | Experiments M2/M4/M4k100: cross-encoder re-ranker (hard negatives, listwise training, per-epoch validation with a fixed epoch rule, scoring of val/test candidate lists, pilot rule for the initialization; `extend` scores deeper ranks with saved weights) |
| `notebooks/aws_M2_reranker.ipynb` | One-click AWS run for M2: smoke test, hard negatives, two initialization pilots, full cross-encoder, push |
| `src/stack.py` | Experiments M3/M4/M4k100: learning-to-rank stack (conditional logit fitted on val) of the first-stage score and a cross-encoder, then T1 on test (runs locally on CPU) |
| `notebooks/aws_M4_reranker.ipynb` | One-click AWS run for M4: cross-encoder trained 3 epochs with per-epoch validation, test scoring of the top-50, push |
| `notebooks/aws_M4k100_extend.ipynb` | One-click AWS run for M4k100: the saved M4 weights score candidate ranks 51-100 (no training), push |
| `src/analysis_c3.py` | C3 diagnostics: exact duplicate reviews and truncation of review concatenations (aggregates only) |
| `report/` | Per-submission notes (what, why, theory, expectation, result) and figures |
| `scripts/` | Entry-point shell scripts (`exp_a.sh`) |
| `notebooks/aws.ipynb` | Runner for the SageMaker notebook: sync, run, push results |
| `results/` | Metrics, configs, and logs of every run (tracked) |
| `submissions/` | Kaggle submission CSVs (tracked) |
| `llm_logs/` | All GPT-4o mini prompts and outputs, if any are used |
