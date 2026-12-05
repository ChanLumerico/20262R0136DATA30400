# 03 — `A_test_bm25_mask.csv` (train-item masking A/B) — failed hypothesis

| | |
|---|---|
| Created | 2026-12-05, `bash scripts/exp_a.sh` (stage A6), from the same scores as #02 |
| Validation run | `results/A6_best_mask.json` (masks the 18k train-split items) |
| Val R@10 (masked) | 0.5610 |
| Kaggle public R@10 | **0.27515** (vs 0.48675 unmasked) |

## What
The model is identical to #02, but all 20,000 train items are removed from the candidate list before taking the top 10.

## Why
Hypothesis H1 came from the EDA. All 20,000 train items are distinct, and 30,000 catalog items never appear in
train, which is enough to hold all 19,858 test items. If test items were drawn only from those 30,000, every
train item in a test top-10 would be a guaranteed miss. Removing train items would shrink the candidate set by
40% for free.

## Method (brief)
For each query $q$ with candidate set $C=\{1..N\}\setminus T$ (where $T$ is the set of train items):
$\hat{y}(q)=\text{top10}_{d\in C}\, s(q,d)$.

It is a prior $P(d \text{ is a test gold}) = 0$ for $d\in T$. The A/B (masked vs unmasked, same scores)
isolates this single variable.

## Expectation (before submitting)
If H1 holds, a gain similar to validation (+0.08, 0.482 → 0.561). If test items do overlap with train, a drop.
One diagnostic was already available: in the unmasked submission #02, 39.2% of the top-1 predictions were
train items.

## Result
Kaggle fell from 0.48675 to 0.27515. **H1 is rejected**: many test gold items are train items.

Rough estimate, not verifiable: assume a gold item is equally easy to retrieve whether or not it is a train
item, and that masking helps the remaining queries as much as on validation (×1.16). Then about half of the
test gold items are train items. If gold items were spread uniformly over the catalog, that share would be
40% (20k/50k).

## Takeaway
- Never mask train items. Masked validation numbers are not a valid proxy (`figures/val_vs_kaggle.png`).
- The failure creates an opportunity. Many test gold items come with 5 extra train reviews, so review-to-review
  matching becomes possible (note 04).
- Lesson about method: a hypothesis drawn from counts (30k ≥ 19,858) is not evidence. The A/B was cheap and decisive.

Reproduce: `python -m src.lexical --split test --k1 3.0 --b 1.0 --query-mode binary --mask-train --exp-id A_test_bm25_mask`
