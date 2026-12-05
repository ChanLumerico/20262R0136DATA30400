# 15 — `B3all_ft_msmarco_listwise.csv` + dense review route (DR)

| | |
|---|---|
| 생성 | 2026-12-05, AWS L4, `notebooks/aws_C3_dense_review.ipynb` (DR-B3 175초, B3all 1,887초, DR-B3all 157초; `results/aws_env_DR.json`) |
| B3all | B3와 같은 설정(MS MARCO bi-encoder, list-wise, 3 epochs, batch 32, lr 2e-5)으로 train **20,000개 전부**를 학습 |
| DR | B3 / B3all encoder로 train 상품의 review 묶음을 인코딩해 query와 비교하는 review 대 review 경로 (`src/dense_review.py`) |
| Val | B3all: 측정 불가 (val 상품을 학습에 사용) · DR-B3 단독 V2\* R@10 / R@100: cos **0.423 / 0.765**, dot 0.402 / 0.754 |
| Kaggle public R@10 | B3all: pending · DR은 단독 제출하지 않고 다음 fusion(C3)의 구성 요소로 쓴다 |

## 무엇을 하나
1. **DR (dense review route)**: 노트 04와 09의 review 경로는 query 단어와 train 상품의 train review를 BM25로 맞췄다.
   DR은 같은 비교를 embedding 공간에서 한다. 상품의 train review 5개를 query와 똑같이(" | "로 이어 붙여 512 token) B3 encoder에 넣고,
   그 vector를 상품의 "review 문서"로 쓴다. 점수는 query vector와의 내적(dot) 또는 cosine이다. Train 상품에만 이 문서가 있다.
2. **B3all**: 최종 제출용 dense 모델. Val 2,000개 상품도 test 정답일 수 있으므로, 그 상품들까지 학습에 넣는다.

## 왜
- 노트 09에서 lexical review 경로를 더하자 Kaggle이 0.650에서 0.685로 올랐다. Validation이 예측한 것보다 큰 이득이다.
  같은 상품에 대한 다른 사람의 review는 단어가 달라도 같은 특징(용도, 불만, 크기 등)을 말하는 경우가 많을 것이다(추정).
  그런 경우는 BM25로는 못 잡고 의미 공간에서만 잡힌다.
- B3는 query(review)와 상품 문서를 정렬하도록 학습됐다. 같은 encoder가 review 묶음 두 개를 비교하는 것은 학습 목표와 직접 같지는 않다.
  다만 두 입력이 같은 종류의 텍스트(review)라서 잘 맞을 가능성이 있다. 이것이 이번 측정의 핵심 질문이다.

## 방법 (요약)
$s_{DR}(q, i) = \langle f(q), f(R_i)\rangle$ 또는 cosine이다. $R_i$는 상품 $i$의 train review 묶음이고, $f$는 B3 encoder다.
Query마다 review 문서 전체(18k 또는 20k)에 대해 평균과 표준편차를 저장하므로, fusion에서 z-score로 쓸 수 있다. 상위 100개만 저장한다.

| Scenario | Query | Review 문서 | 재는 것 |
|---|---|---|---|
| V1 | val, review 5개 | train-split 18k 상품 (review 5개) | 정답이 train 상품이 아닐 때의 오탐 (비용) |
| V2\* | val, review 0–2번 | 18k 상품 + val 2k 상품 (review 3–4번) | 정답에 review 문서가 있을 때의 이득 |
| test | test, review 5개 | train 20k 상품 전부 (review 5개) | 제출용 |

V2\*의 정의는 노트 09의 C2와 같다. 그래서 lexical 경로와 dense 경로를 같은 조건에서 비교할 수 있다.
누출은 없다. V2\*에서 query와 review 문서는 같은 상품의 서로 다른 review이고, B3는 val 상품을 학습하지 않았다.
B3all은 val 상품을 학습했으므로 test 후보만 만든다.

## 실행 전 기대 (결과를 보기 전에 기록)
- **DR 단독, V2\***: 정답 상품의 review 문서(review 2개)를 query(review 3개)로 18k+2k개 중에서 찾는 문제다. R@10 **0.4–0.6** 정도로 추측한다.
  같은 tower로 같은 종류의 텍스트를 비교하므로 꽤 잘 맞겠지만, review 2개짜리 문서는 정보가 적다. 근거가 약한 추측이다.
- **dot vs cos**: review 문서의 vector 크기는 상품마다 다르고 dot은 그 크기에 끌려간다. 그래서 cos가 같거나 더 나을 것으로 본다(추측).
- **z 분포**: test의 top-1 z는 V1(정답 문서 없음)과 V2\*(정답 문서 있음) 사이에 있을 것이다. Test 정답의 일부만 train 상품이기 때문이다(노트 03).
- **B3all 단독 Kaggle**: B3(0.609)보다 약간 높은 **0.61–0.62**. 학습 데이터가 11% 늘고, B3는 3 epoch째에도 val이 오르고 있었다.
  Val 상품을 본 효과(기억)는 노트 08에서 작았으므로(많아야 +0.005) 큰 폭은 기대하지 않는다.
- **C3 fusion (다음 단계, 로컬)**: DR을 C2 최선(w=0.3, τ=4, Kaggle 0.694)에 더하면 Kaggle +0.01–0.03을 기대한다. Lexical 경로와 겹치는 부분이 있을 것이므로 둘의 합보다는 작을 것이다.

## 결과
**DR 진단** (`results/DR_B3_ft_msmarco_listwise.json`, `results/DR_B3all_ft_msmarco_listwise.json`):

| | dot | cos |
|---|---|---|
| V2\* DR 단독 R@10 / R@100 / MRR@10 | 0.402 / 0.754 / 0.220 | **0.423 / 0.765 / 0.227** |
| top-1 z 중앙값: V1 / V2\* / test | 5.14 / 5.23 / 5.38 | 5.12 / 5.19 / 5.32 |
| 100위 z 중앙값 (test) | 3.04 | 3.01 |
| V2\*에서 정답이 top-100에 있을 때 정답의 z 중앙값 | 4.51 | 4.51 |

- DR 단독 R@10은 기대 범위(0.4–0.6)의 아래쪽 끝이다. 정답 상품의 review 문서가 review 2개뿐이라는 약한 조건이 원인 중 하나일 것이다.
- cos가 dot보다 약간 낫다. 기대한 방향이다. review 문서 vector의 크기가 점수를 끌고 가는 효과를 cos가 없애기 때문이다(추정).
- test의 top-1 z가 V1과 V2\* "사이"일 것이라는 기대는 **틀렸다**. test가 둘보다 높다. A7(노트 04)에서 본 것과 같은 현상이다.
  test에서는 query와 review 문서가 둘 다 review 5개라 매칭이 더 뚜렷하기 때문으로 보인다. 그래서 z 분포만으로 test 정답 중 train 상품의 비율을 추정할 수는 없다.
- 정답의 z(중앙값 4.5)는 top-1 z(5.2)보다 낮다. 정답이 1위가 아닌 경우가 많다는 뜻이고, 그래서 DR은 단독 검색기가 아니라 dense 점수에 더하는 보너스로 쓴다(노트 16).

**B3all 학습**: epoch당 약 560초(B3는 480초, 데이터 +11%), train loss 0.1418 → 0.0701 → 0.0546(B3: 0.1504 → 0.0737 → 0.0522). Val로 측정할 수 없다.
B3 단독과 B3all 단독의 test top-10은 평균 68%만 겹치고, top-1은 57%만 같다. 같은 설정이어도 학습 데이터와 순서가 달라지면 꽤 다른 순위를 낸다.

Kaggle: pending.

재현: `python -m src.dense_review --dense-exp B3_ft_msmarco_listwise`,
`python -m src.dense --model sentence-transformers/msmarco-bert-base-dot-v5 --mode train --train-all --loss listwise --epochs 3 --batch-size 32 --lr 2e-5 --save-test --prune-optim --exp-id B3all_ft_msmarco_listwise`,
`python -m src.dense_review --dense-exp B3all_ft_msmarco_listwise`
