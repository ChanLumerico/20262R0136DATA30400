# 02 — `A_test_bm25_nomask.csv` (tuned BM25)

| | |
|---|---|
| Created | 2026-12-05, `bash scripts/exp_a.sh` (stages A2–A5) |
| Validation run | `results/A6_best_nomask.json` (same config as `A5_query_binary`) |
| Config | BM25, fields concatenated (title+store+features+description), k1=3.0, b=1.0, binary query weights |
| Val R@10 / R@100 / R@1000 | 0.4820 / 0.7910 / 0.9555 |
| Kaggle public R@10 | **0.48675** |

## What
BM25 over the catalog, tuned on validation one variable at a time:
model → fields → (k1, b) → how the 5 reviews form a query.

## Why
BM25 fixes the two weaknesses of TF-IDF. Repeated terms saturate (k1), and long documents are normalized
by length (b). Product descriptions vary from 0 to 3,000+ words (EDA), so length normalization matters.

## Method (brief)
$$s(q,d)=\sum_{t\in q} w_{t,q}\;\text{idf}_t\;\frac{\text{tf}_{t,d}(k_1+1)}{\text{tf}_{t,d}+k_1\left(1-b+b\frac{|d|}{\text{avgdl}}\right)},\qquad \text{idf}_t=\ln\!\left(1+\frac{N-\text{df}_t+0.5}{\text{df}_t+0.5}\right)$$

The choices below are listed in the order they were made. Figure: `figures/a_runs.png`.

| Stage | Variable | Best | Val R@10 | Notes |
|---|---|---|---|---|
| A2 | TF-IDF → BM25 (1.2, 0.75) | BM25 | 0.4035 | +0.056 over TF-IDF |
| A3 | Field set | all 4 fields concatenated | 0.4035 | Every subset was worse. Per-field score sums were much worse (0.290 / 0.333): separate length normalization over-rewards matches in very short fields such as store. |
| A4 | k1 × b, 3×3 grid, then one step outward | k1=3.0, b=1.0 | 0.4590 | The optimum sat on the grid edge, so the grid was extended (`figures/a4_grid.png`). b=1.0 is the upper limit, so full length normalization wins. k1 is still at the edge (3.0). |
| A5 | Query weights $w_{t,q}$ | binary (1 per distinct term) | **0.4820** | Raw counts let a word repeated across reviews dominate. Per-review max-norm (0.420) and per-review RRF (0.400) were worse. |

Note: with raw query counts, "sum of per-review scores" equals "concatenate the reviews" exactly, because the
score is linear in $w_{t,q}$. It was therefore not tested as a separate option.

## Expectation (before submitting)
Close to val 0.482, since note 01 showed validation agrees with Kaggle.

## Result
Kaggle 0.48675 (val 0.4820). BM25 gains +0.139 over TF-IDF on Kaggle. Recall@1000 is 0.96
(`figures/recall_curve.png`): the gold item is almost always in the top 1000, but often not in the top 10.
That makes this a good first stage for a reranker.

## Takeaway
- Lexical retrieval finds the right neighborhood but cannot rank finely.
- The tuning has a limit: (k1, b) were fixed before the query weighting changed, so their interaction was not re-tuned.
- Top-1000 candidates are cached for later fusion: `cache/cands_A_test_bm25_nomask.npz`.

Reproduce: `python -m src.lexical --split test --k1 3.0 --b 1.0 --query-mode binary --exp-id A_test_bm25_nomask`
