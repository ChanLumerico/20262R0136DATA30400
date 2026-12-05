# 04 / 05 — `A7_test_zfuse_w1_t5.csv`, `A7_test_zfuse_w0.5_t5.csv` (train reviews as item evidence)

| | |
|---|---|
| Created | 2026-12-05, `python -m src.exp_a7` |
| Base | #02 (BM25 k1=3.0, b=1.0, binary query weights) |
| Validation | `results/A7_summary.json`, `results/A7_V{1,2}_*.json` |
| Val R@10 (mean of V1, V2) | w=1, τ=5: 0.4587 · w=0.5, τ=5: 0.4575 · no expansion: 0.4427 |
| Kaggle public R@10 | pending |

## What
Every train item comes with 5 reviews. These reviews are added as extra evidence for that item, so a test
query is also compared against other reviews of the same product, not only against its catalog text.

## Why
Note 03 showed that a large share of test gold items are train items. Reviews of the same product share
vocabulary that the catalog text lacks: usage, complaints, informal names. Review-to-review matching should
therefore be easier than review-to-catalog matching for those queries.

## Validation design
A validation item's reviews are its query, so validation cannot reproduce the test situation directly.
Two scenarios bracket it:

- **V1, gold without train reviews**: query = all 5 val reviews. Only the 18k train-split items are expanded. This measures the cost for test queries whose gold is not a train item.
- **V2, gold with train reviews**: query = val reviews 0–2. The val item is expanded with reviews 3–4, train-split items with all 5. This measures the benefit, and underestimates it, because test queries have 5 reviews and train items have 5 reviews.

Variants are selected by the mean of V1 and V2, which assumes roughly half of the test golds are train items (note 03).

## Method (brief)
Let $s_m$ be the catalog BM25 score and $s_r$ the BM25 score against the item's concatenated train reviews
($s_r$ exists only for the 20k train items).

| Variant | Score |
|---|---|
| concat | BM25 over (catalog text + reviews) as one document |
| sum (w) | $s_m + w\,s_r$ |
| **z-fusion (w, τ)** | $z_m + w\cdot\max(0,\ z_r-\tau)$, where $z$ is standardized per query ($z_r$ over expanded items only) |

The naive variants failed for an identifiable reason. All reviews share generic vocabulary ("great",
"love", "quality"), so every expanded item gains score and the 20k train items crowd out non-train golds.
In V1, sum with w=2 collapsed R@10 to 0.0055.

z-fusion adds review evidence only when an item's review similarity is an outlier for that query
($\tau$ standard deviations above the mean of expanded items). This is a one-sided test for
"this item's reviews match unusually well".

## Results (validation)
Figure: `figures/a7_tradeoff.png`.

| Variant | V1 R@10 | V2 R@10 | Mean |
|---|---|---|---|
| none | 0.4820 | 0.4035 | 0.4427 |
| concat | 0.2940 | 0.4830 | 0.3885 |
| sum w=0.5 / 1 / 2 | 0.2100 / 0.0615 / 0.0055 | 0.5380 / 0.5360 / 0.5000 | 0.374 / 0.299 / 0.253 |
| z-fusion w=0.5, τ=5 | 0.4610 | 0.4540 | 0.4575 |
| **z-fusion w=1, τ=5** | 0.4385 | 0.4790 | **0.4587** |
| z-fusion w=1, τ=2 | 0.2450 | 0.5215 | 0.3832 |

All 16 (w, τ) combinations are in `results/A7_summary.json`. τ=5 is the edge of the grid.

## Expectation (before submitting)
A small gain over #02 (0.487) if the half-and-half assumption holds, perhaps more because V2 underestimates
the test benefit. The two submissions differ only in w. If w=1 scores higher than w=0.5, queries with a train
gold dominate the test set, and more aggressive use of reviews would pay off.

## Takeaway (so far)
- Even when the gold has reviews (V2), lexical review matching tops out around 0.54. Generic review vocabulary limits BM25.
- This points to dense (semantic) encoders. They should also make the review-to-review route stronger.

Reproduce: `python -m src.exp_a7`
