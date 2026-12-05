# 01 — `A_test_tfidf_nomask.csv` (TF-IDF baseline)

| | |
|---|---|
| Created | 2026-12-05, `bash scripts/exp_a.sh` (stage A1) |
| Validation run | `results/A1_tfidf_all.json` |
| Val R@10 / R@100 / R@1000 | 0.3475 / 0.7010 / 0.9590 |
| Kaggle public R@10 | **0.34736** |

## What
All five reviews of a query are joined into one bag of words. Each catalog item is the bag of words of
title + store + features + description. Items are ranked by TF-IDF cosine similarity.

## Why
This is the simplest lexical baseline, and every later method is measured against it. The EDA showed that
on average 46% of a product's title tokens appear somewhere in its five reviews
(`train_mean_title_token_coverage_in_reviews` = 0.461), so word overlap carries real signal.

## Method (brief)
Text cleaning removes HTML tags and `[[VIDEOID:…]]` markup, keeps the product name inside `[[ASIN:…]]`, then
lowercases and drops English stop words.

- Term weight: $w_{t,d} = \text{tf}_{t,d}\cdot \text{idf}_t$, with $\text{idf}_t = \ln\frac{1+N}{1+\text{df}_t}+1$. Vectors are L2-normalized.
- Score: $s(q,d) = \cos(\mathbf{q}, \mathbf{d})$.

Implementation: one sparse product $Q W^\top$ over a 99,449-term vocabulary (`src/lexical.py`).

## Expectation (before submitting)
Roughly the validation value (0.35). This submission also checks whether local validation agrees with the leaderboard.

## Result
Kaggle 0.34736 against val 0.3475, a difference of 0.0001. The validation split is a reliable proxy.

## Takeaway
TF-IDF has no term-frequency saturation and only crude length handling. Long, repetitive review text
over-weights a few frequent words. This motivates BM25 (note 02).

Reproduce: `python -m src.lexical --split test --model tfidf --exp-id A_test_tfidf_nomask`
