# 01 — `A_test_tfidf_nomask.csv` (TF-IDF baseline)

| | |
|---|---|
| 생성 | 2026-12-05, `bash scripts/exp_a.sh` (stage A1) |
| Validation run | `results/A1_tfidf_all.json` |
| Val R@10 / R@100 / R@1000 | 0.3475 / 0.7010 / 0.9590 |
| Kaggle public R@10 | **0.34736** |

## 무엇을 했나
Query의 review 5개를 하나의 bag of words로 합친다. Catalog 상품은 title + store + features + description의
bag of words로 표현한다. 둘 사이의 TF-IDF cosine similarity로 순위를 매긴다.

## 왜
가장 단순한 lexical baseline이고, 이후 모든 방법의 비교 기준이 된다. EDA에서 상품 title token의 평균 46%가
그 상품의 review 5개 어딘가에 등장했다 (`train_mean_title_token_coverage_in_reviews` = 0.461). 즉 단어 겹침에
실제 신호가 있다.

## 방법 (요약)
전처리는 HTML tag와 `[[VIDEOID:…]]` markup을 지우고, `[[ASIN:…]]` 안의 상품명은 남긴다. 이어서 소문자화하고
English stop word를 제거한다.

- Term weight: $w_{t,d} = \text{tf}_{t,d}\cdot \text{idf}_t$, $\text{idf}_t = \ln\frac{1+N}{1+\text{df}_t}+1$. Vector는 L2-normalize한다.
- Score: $s(q,d) = \cos(\mathbf{q}, \mathbf{d})$.

구현은 vocabulary 99,449개 위의 sparse 행렬곱 $Q W^\top$ 한 번이다 (`src/lexical.py`).

## 제출 전 기대
Validation 값(0.35) 근처. 이 제출로 local validation이 leaderboard와 맞는지도 확인한다.

## 결과
Kaggle 0.34736, val 0.3475로 차이는 0.0001이다. Validation split이 믿을 만한 proxy임이 확인됐다.

## 교훈
TF-IDF에는 term frequency saturation이 없고 length 처리도 거칠다. 길고 반복이 많은 review에서는 자주 나오는
몇 단어가 과대 반영된다. 그래서 다음은 BM25다 (노트 02).

재현: `python -m src.lexical --split test --model tfidf --exp-id A_test_tfidf_nomask`
