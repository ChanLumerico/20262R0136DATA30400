# 08 — `B3_ft_msmarco_listwise.csv` (bi-encoder fine-tuning, list-wise in-batch negatives)

| | |
|---|---|
| 생성 | 2026-12-05, AWS L4, `notebooks/aws_B_dense.ipynb` (`python -m src.dense --mode train`) |
| 출발점 | B2 (`sentence-transformers/msmarco-bert-base-dot-v5`), mean pooling, dot |
| 학습 | train-split 18,000 pairs, batch 32 (in-batch negative 31개), 3 epochs, AdamW lr 2e-5, warmup 10% + linear decay, bf16, gradient checkpointing |
| 시간 | epoch당 학습 약 480초 + 평가 약 190초, 전체 1,999초 (33분) |
| Val R@10 / R@100 / R@1000 | **0.5805 / 0.9015 / 0.9940** (MRR@10 0.3486) |
| Kaggle public R@10 | **0.60932** (val +0.029, 당시 best) |

## 무엇을 했나
B2 encoder를 train query(review 5개)와 정답 상품 문서 쌍으로 fine-tuning했다. 같은 batch의 다른 상품 문서를 negative로 썼다.

## 왜
노트 06에서 B2는 domain mismatch 때문에 BM25보다 낮았다. 이 과제의 query–문서 구조로 직접 학습하면
"review가 말하는 상품"과 "catalog 설명"을 같은 공간에 정렬할 수 있다. 결과표의 필수 항목인 learning-to-rank fine-tuning 점수이기도 하다.

## 방법 (요약)
List-wise softmax (InfoNCE) loss. Batch $\{(q_i, d_i)\}_{i=1}^{B}$에서

$$\mathcal{L} = -\frac{1}{B}\sum_{i=1}^{B}\log\frac{\exp(s(q_i,d_i))}{\sum_{j=1}^{B}\exp(s(q_i,d_j))},\qquad s(q,d)=\langle f(q), f(d)\rangle$$

이것은 정답 문서를 batch 안의 B개 후보 중 1위로 올리도록 하는 순위 학습이다(Plackett–Luce 모델의 top-1 likelihood).
Train 상품은 query마다 하나뿐이므로, batch 안에 같은 상품이 두 번 나오는 false negative는 없다.
pairwise(RankNet식 $\text{softplus}(s^-_{ij}-s^+_i)$)와 pointwise(BCE)도 같은 코드에 구현돼 있고, 다음 비교 실험이다.

## 결과 (validation)
Figure: `figures/b3_training.png`.

| Epoch | train loss | val R@10 | val R@100 | val R@1000 |
|---|---|---|---|---|
| 0 (B2 zero-shot) | – | 0.3760 | 0.7100 | 0.9195 |
| 1 | 0.1504 | 0.5430 | 0.8790 | 0.9895 |
| 2 | 0.0737 | 0.5725 | 0.8960 | 0.9935 |
| 3 | 0.0522 | **0.5805** | **0.9015** | **0.9940** |

- 1 epoch만에 R@10이 +0.167 올랐다. 이후 증가 폭은 줄었지만 epoch 3에서도 아직 오르고 있다.
- BM25 최선과 비교하면 R@10 +0.099, R@100 +0.111이다. R@1000 0.994이므로 reranking의 1차 후보 생성기로 매우 좋다.

**BM25와의 상보성** (val, gold_rank 비교):

| | R@10 | R@100 |
|---|---|---|
| BM25만 맞힘 | 0.1000 | 0.0355 |
| B3만 맞힘 | 0.1985 | 0.1460 |
| 둘 중 하나라도 (oracle) | **0.6805** | **0.9370** |

둘이 맞히는 query가 꽤 다르다. BM25만 맞히는 10%는 상품명이나 모델명처럼 정확한 문자열 일치에 의존하는 경우로 보인다(추정, 사례 미확인).
Fusion(실험 C)의 여지가 크다.

## 제출 전 기대
Validation 상품은 학습에 쓰지 않았으므로 val 0.58은 "처음 보는 상품"에 대한 성능이다. 반면 test 정답의 상당수는
train 상품이고(노트 03), B3는 그중 18k개의 문서를 그 상품의 review와 가깝게 학습했다. 따라서 **Kaggle은 val보다 높을 것으로 기대한다.**
A7에서 train 정보를 쓴 방법이 val 추정보다 Kaggle에서 0.1 높았던 것과 같은 방향이다.

## 결과 (Kaggle)
0.60932로 val(0.5805)보다 0.029 높았고, 당시 best였다(A7 0.564 대비 +0.045). 그런데 학습하지 않은 B2도 val보다 0.024 높았다.
따라서 "train 상품을 기억한 효과로 크게 오를 것"이라던 기대는 대부분 틀렸다. 추가 효과는 많아야 +0.005 수준이다.
Validation 상품을 학습에서 뺀 설계가 test를 크게 왜곡하지 않는다는 뜻이기도 하다.

## 다음
1. C: BM25, A7 review 경로, B3를 fusion한다. `results/cands/`와 `cache/`의 후보로 로컬에서 할 수 있다.
2. 최종 제출용으로 train 2만 개 전부로 학습한다(`--train-all`). Val 2k 상품도 test 정답일 수 있기 때문이다.
3. 남은 B 비교: loss(pairwise / pointwise), query 방식(`mean_reviews`, 512 token 절단 회피), hard negative.

재현: `python -m src.dense --model sentence-transformers/msmarco-bert-base-dot-v5 --mode train --loss listwise --epochs 3 --batch-size 32 --lr 2e-5 --save-test --exp-id B3_ft_msmarco_listwise`
