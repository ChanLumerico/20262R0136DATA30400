# Submission log and experiment notes

One note per Kaggle submission. Each note covers what was tried, why, the theory in brief,
what we expected before submitting, what happened, and what we learned. Every number comes from
`results/*.json`. Figures are built from those files with `python -m src.report_figures`.

Task: given 5 reviews of one product, rank 10 candidates from a 50,000-item catalog. Metric: Recall@10.
Local validation: 2,000 train queries held out by item, stratified by category (`results/split_val.json`).

## Submissions

| # | File (`submissions/`) | Method | Val R@10 | Kaggle public R@10 | Note |
|---|---|---|---|---|---|
| 01 | `A_test_tfidf_nomask.csv` | TF-IDF cosine, all catalog fields | 0.3475 | **0.34736** | [01](subs/01_A_test_tfidf_nomask.md) |
| 02 | `A_test_bm25_nomask.csv` | BM25 (k1=3.0, b=1.0), all fields, binary query terms | 0.4820 | **0.48675** | [02](subs/02_A_test_bm25_nomask.md) |
| 03 | `A_test_bm25_mask.csv` | #02 with all 20k train items removed from the candidates | 0.5610* | **0.27515** | [03](subs/03_A_test_bm25_mask.md) |
| 04 | `A7_test_zfuse_w1_t5.csv` | #02 + train reviews as item evidence, calibrated z-fusion (w=1, τ=5) | 0.4587† | pending | [04](subs/04_A7_test_zfuse.md) |
| 05 | `A7_test_zfuse_w0.5_t5.csv` | same as #04 with w=0.5 (more conservative) | 0.4575† | pending | [04](subs/04_A7_test_zfuse.md) |

\* Masked validation. It assumed test items are disjoint from train items, and Kaggle rejected that assumption, so this is not a valid proxy.
† Mean of two validation scenarios (gold item without / with train reviews). Validation cannot reproduce this setting exactly; see note 04.

## Figures

| Figure | Shows |
|---|---|
| ![](figures/a_runs.png) | Every validation run of experiment A, including the ones that failed |
| ![](figures/a4_grid.png) | BM25 k1 × b grid with the one-step extension |
| ![](figures/recall_curve.png) | Recall@k (k = 1…1000) for TF-IDF, default BM25, and the best BM25 |
| ![](figures/val_vs_kaggle.png) | Local validation vs Kaggle public score |
| ![](figures/a7_tradeoff.png) | A7 trade-off: gains when the gold item has train reviews, losses when it does not |

## Running conclusions

1. BM25 beats TF-IDF by 0.14 on Kaggle (0.347 → 0.487). Most of the gain comes from tuning (k1, b) and binary query term weights.
2. Unmasked local validation predicts Kaggle within 0.005, so it can be used for model selection.
3. Test gold items overlap heavily with train items: masking train items dropped Kaggle from 0.487 to 0.275.
4. Lexical matching alone stays below 0.5, while the leaderboard top is above 0.8. Semantic (dense) retrieval and better use of train reviews are the next levers.
