# Which Product Are These Reviews About?

DATA304 Big Data Analysis (2026 Fall) final project. Given five reviews of the same product, retrieve the top-10 candidate product IDs from a 50,000-item catalog. Evaluated by Recall@10.

## Setup

Python 3.10 or newer.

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
bash scripts/run.sh          # about 10 min on a laptop CPU
bash scripts/run.sh full     # about one day on one GPU (NVIDIA L4 class)
```

Both modes write `outputs/2022320102_final.csv`, the final submission (#44, `submissions/N2_test_route_ltr_csls_sinkhorn.csv`). Intermediate files go to `outputs/repro/<mode>/`, so the tracked `results/` and `submissions/` are never modified. A finished step is skipped when the script is started again.

- **Default mode (`cpu`)** recomputes every CPU stage from the 4 data files:
  - the validation split,
  - BM25, the train-review route and z-score fusion,
  - T1 re-ranking (CSLS, then capacity Sinkhorn) and the 230-item candidate lists,
  - the regime-gated learning-to-rank stack fitted on the validation queries, and T1 again.

  It takes the outputs of the GPU-trained models from git (`results/cands/`): the dense bi-encoder's top-100 lists (`B3_ft_msmarco_listwise_*`), the dense review route (`DR_B3_ft_msmarco_listwise_cos_*`), the logits of the two cross-encoders (`M4k100_ce_*`, `M5k100_ce_*`) and of the review-to-review cross-encoder (`R2u230_r2r_*`). The output is byte-identical to `submissions/N2_test_route_ltr_csls_sinkhorn.csv`.
- **`full` mode** also retrains every model from its public checkpoint, downloaded from the Hugging Face Hub:
  - the dense bi-encoder (B3) and the review-to-review cross-encoder (R2) from `sentence-transformers/msmarco-bert-base-dot-v5`,
  - the base cross-encoder (M4) from `bert-base-uncased`,
  - the large cross-encoder (M5) from `google-bert/bert-large-uncased`.

  It runs on CUDA, MPS or CPU, but needs a GPU in practice (measured: B3 0.6 h, M4 4 h and M5 10.6 h on an L4; R2 9 h on an Apple M4 Max). The submitted R2 drew its hard negatives from B3s, a second run of the same B3 recipe; `full` mode uses the retrained B3 for all of them. GPU training is not bit-reproducible, so the final step reports the overlap with the submitted file.

**Pretrained models.** The final pipeline uses only `bert-base-uncased`, `bert-large-uncased` (no fine-tuning) and `sentence-transformers/msmarco-bert-base-dot-v5` (fine-tuned on MS MARCO, per its model card); none was fine-tuned on Amazon data. The Qwen3-Reranker-0.6B experiments (Q1, submissions #38–#43, Kaggle up to 0.86111) are kept in the repository as records but are not part of the final submission, because that model's published training-data list is incomplete (report section 4.1, `report/subs/44_N_no_qwen.md`).

Checks run along the way (`src/repro.py`): the data checksums, the validation split, the chosen fusion weight, and that the regenerated candidate lists equal the lists that every stored model score belongs to. Environment variables: `STUDENT_ID`, `PYTHON` (default `python3`), `DATA_DIR`.

The report is submitted as a PDF on the LMS. Its figures are in `report/figures/` (rebuilt with `python -m src.report_figures`), and the per-submission notes behind it are in `report/README.md` and `report/subs/`.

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
| `src/rerank.py` | Experiments M2/M4/M4k100/M5/M6/Q1: cross-encoder re-ranker (BERT, or Qwen3-Reranker as a cross-encoder for Q1, excluded from the final submission) (hard negatives, listwise training, per-epoch validation with a fixed epoch rule, scoring of val/test candidate lists, pilot rule for the initialization; `extend` scores deeper ranks, or a skipped test pass, with saved weights) |
| `notebooks/aws_M2_reranker.ipynb` | One-click AWS run for M2: smoke test, hard negatives, two initialization pilots, full cross-encoder, push |
| `src/stack.py` | Experiments M3/M4/M4k100/M5: learning-to-rank stack (conditional logit fitted on val) of the first-stage score and one or more cross-encoders, then T1 on test (runs locally on CPU); `--gate` decides on val whether a new cross-encoder is worth its test pass |
| `notebooks/aws_M4_reranker.ipynb` | One-click AWS run for M4: cross-encoder trained 3 epochs with per-epoch validation, test scoring of the top-50, push |
| `notebooks/aws_M4k100_extend.ipynb` | One-click AWS run for M4k100: the saved M4 weights score candidate ranks 51-100 (no training), push |
| `notebooks/aws_M5_large.ipynb` | One-click AWS run for M5: bert-large cross-encoder (2 epochs, val top-100), the val gate, and the test top-100 only if the gate passes, push |
| `notebooks/aws_M6_itemview.ipynb` | One-click AWS run for M6: bert-large cross-encoder with a 224-token review budget so that more of the item text fits, the val gate against the M4 + M5 stack, and the test top-100 only if the gate passes, push |
| `src/analysis_c3.py` | C3 diagnostics: exact duplicate reviews and truncation of review concatenations (aggregates only) |
| `src/qwen_pilot.py` | Q pilots (note 33): zero-shot Qwen3-Reranker-0.6B and Qwen3-Embedding-0.6B scores as extra stack features on val |
| `scripts/prep_negatives_mps.sh` | Q1 hard negatives on an Apple-silicon GPU: B3 recipe retrained (B3s), then B3s + BM25 negatives |
| `scripts/run_q1_pod.sh` | Q1 on a rented CUDA GPU: Qwen3-Reranker-0.6B fine-tuned with the M4/M5 recipe, the val gate, and the test top-100 only if it passes |
| `src/route_stack.py` | Experiment R1 (note 35): route-aware stack: the train-review route as learned features, review-time and rating gaps, dense review route, and (`--features ...,r2r`) the R2 review-to-review logits; fitted on the mixture of the two val scenarios (gold without / with train reviews), then T1; saves the cross-fitted val scores for error analysis (runs locally on CPU); `--regime` (note 41): two experts (candidates with / without train reviews) mixed by a per-query gate; `--r2r-center` (note 43): R2 minus the query median; `--lists` (note 44): candidate lists deeper than the cross-encoders (final submission N2: M4 + M5 on the 230-item lists, no Q1) |
| `src/r2r.py` | Experiment R2: review-to-review cross-encoder trained on random splits of each train product's reviews; scores the candidates that carry train reviews (val V1/V2*, test) |
| `scripts/run_r2_mps.sh` | R2 on an Apple-silicon GPU (MPS) with a memory cap that keeps it out of swap |
| `src/diag_item_view.py` | M6 check (note 32a): M5 vs. M6 on val by the share of the gold item text seen and by review length, and what M6 adds to the stack (aggregates only) |
| `src/cases.py` | Case candidates for the report: val query ids, ranks per stage, lengths and catalog titles by failure/success type (no review text) |
| `src/deepen.py` | Experiments D/U (notes 39-40): candidate lists at depth 200, plus 30 dense-only items (the 230-item lists of the final system) |
| `scripts/run_q1_deep_pod.sh`, `scripts/run_q1_union_pod.sh` | Q1 scores of ranks 101-200 and of the 30 dense items (CUDA) |
| `scripts/run_r2_deep_mps.sh`, `scripts/run_r2_union_mps.sh` | R2 scores of the same extra candidates (MPS) |
| `src/r2q.py` | Q1R pilot (note 42): the Q1 weights read a candidate's train reviews as the document; failed its val rule, not in the final system |
| `src/cases_final.py` | Case candidates from the final system (out-of-fold val scores, V1 and V2*): ids, ranks, gate probability and catalog titles, no review text |
| `report/` | Per-submission notes (what, why, theory, expectation, result) and figures |
| `src/repro.py` | Checks used by `scripts/run.sh` (data checksums, split, fusion weight, candidate lists, final file) |
| `scripts/` | Entry-point shell scripts: `run.sh` (reproduction of the final submission), `exp_a.sh` |
| `notebooks/aws.ipynb` | Runner for the SageMaker notebook: sync, run, push results |
| `results/` | Metrics, configs, and logs of every run (tracked) |
| `submissions/` | Kaggle submission CSVs (tracked) |
| `llm_logs/` | All GPT-4o mini prompts and outputs, if any are used |
