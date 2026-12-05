# 02 — `A_test_bm25_nomask.csv` (tuned BM25)

| | |
|---|---|
| 생성 | 2026-12-05, `bash scripts/exp_a.sh` (stage A2–A5) |
| Validation run | `results/A6_best_nomask.json` (`A5_query_binary`와 같은 config) |
| Config | BM25, field 이어 붙이기 (title+store+features+description), k1=3.0, b=1.0, binary query weight |
| Val R@10 / R@100 / R@1000 | 0.4820 / 0.7910 / 0.9555 |
| Kaggle public R@10 | **0.48675** |

## 무엇을 했나
Catalog 위의 BM25를 validation으로 tuning했다. 변수는 한 번에 하나씩 바꿨고, 순서는
model → field → (k1, b) → review 5개로 query를 만드는 방식이다.

## 왜
BM25는 TF-IDF의 두 약점을 고친다. 반복된 term은 saturation되고 (k1), 긴 문서는 length로 정규화된다 (b).
EDA에서 상품 description 길이가 0단어부터 3,000단어 이상까지 퍼져 있었으므로, length normalization이 중요하다.

## 방법 (요약)
$$s(q,d)=\sum_{t\in q} w_{t,q}\;\text{idf}_t\;\frac{\text{tf}_{t,d}(k_1+1)}{\text{tf}_{t,d}+k_1\left(1-b+b\frac{|d|}{\text{avgdl}}\right)},\qquad \text{idf}_t=\ln\!\left(1+\frac{N-\text{df}_t+0.5}{\text{df}_t+0.5}\right)$$

결정한 순서대로 정리한다. Figure: `figures/a_runs.png`.

| Stage | 변수 | Best | Val R@10 | 비고 |
|---|---|---|---|---|
| A2 | TF-IDF → BM25 (1.2, 0.75) | BM25 | 0.4035 | TF-IDF 대비 +0.056 |
| A3 | Field 조합 | 4개 field 전부 이어 붙이기 | 0.4035 | 모든 부분 조합이 더 나빴다. Field별 score 합은 훨씬 나빴다 (0.290 / 0.333). Field마다 따로 length normalization을 하면 store처럼 아주 짧은 field의 match가 과대 보상되기 때문으로 보인다. |
| A4 | k1 × b, 3×3 grid 후 바깥으로 한 단계 | k1=3.0, b=1.0 | 0.4590 | 최적값이 grid 경계에 걸려 확장했다 (`figures/a4_grid.png`). b=1.0은 상한값이므로 full length normalization이 이긴 셈이다. k1은 여전히 경계값(3.0)이다. |
| A5 | Query weight $w_{t,q}$ | binary (서로 다른 term마다 1) | **0.4820** | Raw count를 쓰면 여러 review에 반복된 한 단어가 점수를 지배한다. Per-review max-norm (0.420)과 per-review RRF (0.400)는 더 나빴다. |

참고: query에 raw count를 쓰면 "review별 score의 합"과 "review를 이어 붙인 score"는 정확히 같다. Score가
$w_{t,q}$에 대해 선형이기 때문이다. 그래서 별도 option으로 실험하지 않았다.

## 제출 전 기대
노트 01에서 validation이 Kaggle과 맞았으므로, val 0.482 근처를 기대했다.

## 결과
Kaggle 0.48675 (val 0.4820). Kaggle에서 TF-IDF 대비 +0.139다. Recall@1000은 0.96이다
(`figures/recall_curve.png`). 정답은 거의 항상 top 1000 안에 있지만 top 10에는 자주 들지 못한다. 그래서 이 모델은
reranker 앞단의 first stage로 적합하다.

## 교훈
- Lexical retrieval은 정답 주변까지는 찾지만 세밀한 순위는 매기지 못한다.
- Tuning에는 한계가 있다. (k1, b)를 query weight를 바꾸기 전에 고정했으므로, 둘의 상호작용은 다시 tuning하지 않았다.
- 이후 fusion을 위해 top-1000 candidate를 cache했다: `cache/cands_A_test_bm25_nomask.npz`.

재현: `python -m src.lexical --split test --k1 3.0 --b 1.0 --query-mode binary --exp-id A_test_bm25_nomask`
