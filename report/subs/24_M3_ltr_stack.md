# 24–25 — M3: 1단계 점수 + cross-encoder의 learning-to-rank stack, 그 위에 T1 (`M3_test_C2_ce_*.csv`)

| | |
|---|---|
| 생성 | 2026-12-06, 로컬 Mac CPU. `python -m src.stack` (약 8초) |
| 입력 | 1단계 fused 점수 s (test: C2 best, review route 포함 / val: C1)와 M2 cross-encoder logit c (노트 23) |
| 바꾼 것 | 두 점수를 학습한 가중치로 더한다: $w_s\,s + w_c\,c$. #24는 그 위에 T1(CSLS → capacity Sinkhorn)을 다시 적용한다 |
| Val R@10 | C1 0.6405 → stack **0.6885** (2-fold, +0.048) → stack + T1 0.696 (val pool 2,000) |
| Kaggle public R@10 | #24 (stack + T1, main) **0.75375** (T1 best 대비 +0.0271, 새 best) · #25 (stack만) **0.74740** |

## 무엇을 했나
1. **Learning-to-rank stack**: 후보마다 feature 2개(1단계 점수 s, cross-encoder logit c)를 둔다. Query의 후보 목록 위에서 softmax를 취하는 선형 모델을 val로 학습한다.
2. **T1 다시 적용 (#24)**: stack 점수를 base로 해서 test query 전체를 함께 보고 순서를 고친다(노트 21의 방법 그대로, K = 30).

#25는 1만 적용한 ablation이다. #24 − #25가 cross-encoder 위에서 T1이 더하는 몫이다.

## 왜 (진단)
- **두 점수는 다른 오류를 낸다** (노트 23, figure `figures/m3_reranker.png` 오른쪽).
  - Cross-encoder는 1단계가 11–50위에 둔 정답의 41–51%를 top-10으로 올린다.
  - 그러나 1단계가 2–10위에 둔 정답의 19%를 떨어뜨린다.
  - 둘을 결합하면 양쪽 장점을 함께 가질 수 있다.
- **1단계에는 cross-encoder가 볼 수 없는 신호가 있다.** Train-review route(test review와 train 상품의 review를 비교, Kaggle +0.044)다. Cross-encoder는 상품 text만 보므로 이 신호가 없다.
- **T1은 base 점수가 무엇이든 마지막에 적용할 수 있다** (노트 21의 교훈). 상품 하나는 최대 한 query의 정답이라는 구조는 점수 함수와 무관하다.

## 이론
- **Conditional logit** (McFadden 1974) = 선형 scorer를 쓴 ListNet top-1 loss (Cao et al. 2007):
  $P(d \mid q) = \mathrm{softmax}_{d \in \text{후보}(q)}(w_s\,s_{qd} + w_c\,c_{qd})$.
  - 정답의 log-likelihood를 최대화하는 $(w_s, w_c)$를 val에서 구한다. Negative log-likelihood는 w에 대해 convex(log-sum-exp of linear)라서 해가 하나다.
  - Parameter는 2개이고, grid sweep 없이 최적화 한 번으로 정한다.
- **점수 보간은 re-ranking의 표준 관행이다.** 1단계 점수와 BERT re-ranker 점수를 선형으로 섞으면 re-ranker 단독보다 낫다는 결과가 반복해서 보고됐다(예: Birch, Yilmaz et al. 2019). 여기서는 보간 가중치를 val의 likelihood로 학습한다.
- **Score scale도 함께 정해진다.** MLE는 상대 가중치뿐 아니라 점수의 온도까지 맞춘다. 실제로 stack 점수 위에서 T1의 β를 따로 MLE로 구하니 1.014였다. 1에 가까우므로, stack이 이미 calibrate된 점수라는 것과 맞는다.
- **Review route는 학습하지 않는다.** Val 정답은 train 상품이라 route를 val에서 검증할 수 없다(노트 09). 그래서 test에서는 Kaggle로 고른 C2 fusion을 1단계 점수로 그대로 쓰고, cross-encoder의 상대 가중치만 val에서 배운다.

## 학습 결과 (val 2,000 query, C1 top-50)
| | $w_s$ | $w_c$ |
|---|---|---|
| 전체 val | 1.428 | 0.780 |
| fold 1 (1,000 query) | 1.343 | 0.800 |
| fold 2 (1,000 query) | 1.512 | 0.763 |

Fold 사이 차이가 작다. 1단계 top-30만 써도 (1.421, 0.779)로 거의 같다.

| Val | R@1 | R@10 | R@30 | MRR@10 |
|---|---|---|---|---|
| 1단계 C1 | 0.3005 | 0.6405 | 0.785 | 0.3966 |
| Cross-encoder 단독 (#23) | 0.344 | 0.6585 | 0.802 | 0.4376 |
| **Stack (2-fold: 한쪽 절반으로 학습, 다른 절반에서 평가)** | **0.3715** | **0.6885** | 0.8095 | **0.4668** |
| Stack + T1 (val pool 2,000, K = 30, in-sample) | 0.3775 | 0.696 | 0.8095 | 0.4724 |

- Stack은 1단계 오류의 13.4%를 고친다. Cross-encoder 단독(5.0%)의 2.7배다.
- 1단계 정답 순위별로 보면, 1단계가 맞힌 정답(1–10위)은 거의 지키고(100% / 91%), 놓친 정답(11–20위)은 cross-encoder 단독만큼 올린다(51%). 21–50위에서는 cross-encoder 단독보다 덜 올린다(28% vs 41%).
- Val pool(2,000)에서 T1의 이득은 stack 위에서 +0.0095다. C1 위에서(+0.0015, K = 30)보다 크다.
  - Stack의 top-1 공유율은 C1보다 낮다(0.052 vs 0.075). 그런데도 이득이 크다.
  - Cross-encoder 점수에도 상품별 편향(어떤 query에나 높게 나오는 상품)이 있고, CSLS가 이를 고치는 것으로 보인다(추정).

## Test 적용
- 후보: T1 best(#21)의 query별 top-30. Cross-encoder 점수(노트 23)가 있는 후보가 이것뿐이다.
- 1단계 점수: 같은 상품의 C2 best fused 점수. T1 목록은 C2 top-100의 순서를 바꾼 것이라 30개 모두의 점수가 있다(코드에서 확인).
- T1: pool은 test query 19,858개의 top-30이다. β는 val stack 점수를 top-30으로 자른 것에서 MLE로 정했다(β = 1.014, CSLS 점수에서 0.536).

| | top-1 공유율 | 서로 다른 top-1 | #21(T1 best)과 top-1 같음 | #21과 top-10 겹침 |
|---|---|---|---|---|
| C2 best (1단계) | 0.561 | 12,473 | – | – |
| #21 T1 best | 0.308 | 16,593 | – | – |
| #25 stack | 0.439 | 14,646 | 0.568 | 0.671 |
| #24 stack + T1 | **0.246** | **17,320** | 0.599 | 0.691 |

- Stack만으로 top-1 공유율이 0.561 → 0.439로 줄었다. Cross-encoder가 hub 상품에 덜 끌린다는 뜻이다.
- T1까지 적용하면 0.246으로, T1 best보다 낮다.

## 제출 전 기대 (Kaggle 확인 전에 작성)
- **#25 (stack만)**
  - Val에서 1단계 top-30을 후보로 쓰면 stack이 오류의 11.1%를 고친다(0.6405 → 0.6805).
  - 이를 C2 best의 오류(1 − 0.694 = 0.306)에 곱하고, test로 옮겨 가는 비율을 0.7–1.1로 둔다.
    - 낮추는 요인: route가 이미 고친 오류 일부를 cross-encoder도 고친다(겹침).
    - 높이는 요인: dense 계열은 Kaggle이 val보다 높았다(결론 9).
  - 0.694 + 0.306 × 0.111 × {0.7, 0.9, 1.1} = 0.718 / **0.725** / 0.731. **기대 약 0.725** (범위 0.715–0.735). T1 best(0.727)와 비슷한 수준이다.
- **#24 (stack + T1, main)**
  - 노트 21과 같은 방법: BM25 testbed에서 "고친 오류의 비율"을 base의 top-1 공유율로 보간한다. #25의 공유율 0.439에서 9.65%다.
  - Test에서 fused 점수는 BM25 대비 0.91배를 고쳤다(노트 21). Stack은 val에서 C1보다 T1이 잘 작동했으므로(위 표), 이 배율을 0.9–1.5(중심 1.1)로 둔다.
  - 0.725 + 0.275 × 0.0965 × {0.9, 1.1, 1.5}. 범위의 양 끝에는 #25 범위의 양 끝을 같이 넣었다.
  - **기대 약 0.754** (범위 0.742–0.770). T1 best(0.727)보다 높은 새 best를 기대한다.
- **해석 기준**
  - #24 ≤ 0.727: cross-encoder의 이득이 test에서 route와 T1이 고친 오류와 거의 겹친다.
  - #24 − #25 < 0.01: cross-encoder가 hub 충돌을 이미 대부분 풀어서, T1이 고칠 것이 남지 않았다.
  - #25 < 0.715: val의 1단계(C1, route 없음)와 test의 1단계(C2, route 있음)가 달라서, val에서 배운 가중치가 test에 맞지 않는다.
- **위험**
  - Route의 가중치(w=0.3, τ=4)는 cross-encoder 없이 Kaggle로 고른 값이다. Cross-encoder와 함께라면 최적값이 다를 수 있다. Sweep을 피하기 위해 다시 고르지 않았다.
  - Test 후보는 T1 목록의 top-30이다. 31–100위의 정답은 올라올 수 없다.

## 메모
- 외부 데이터·모델·API를 쓰지 않았다. 학습에는 val label만 쓰고, test는 transductive 단계(T1)에서 후보 목록과 점수만 함께 본다.
- 재현: `python -m src.stack` (입력: `results/cands/{C1_B3_alpha0.2_val, M2_ce_val, C2_test_B3_a0.2_w0.3_t4, M2_ce_test}.npz`). 같은 입력에서 CSV가 byte 단위로 같게 다시 나오는 것을 확인했다.

## 결과 (Kaggle)

| | 제출 전 기대 (중심 / 범위) | Kaggle | C2 best 대비 | T1 best 대비 |
|---|---|---|---|---|
| #24 stack + T1 (main) | 0.754 / 0.742–0.770 | **0.75375** (best) | +0.0598 | **+0.0271** |
| #25 stack만 | 0.725 / 0.715–0.735 | **0.74740** | +0.0534 | +0.0209 |
| #24 − #25 (stack 위 T1의 몫) | +0.029 | **+0.0064** | | |

- **#24는 중심 기대와 거의 같다. 하지만 두 오차가 상쇄된 결과다.** #25는 기대보다 0.022 높았고, T1의 추가 몫은 기대보다 0.023 작았다. 두 부분의 예측은 모두 틀렸다.

**1. Stack의 이득이 val보다 크게 옮겨 갔다.**
- #25는 C2 best 오류의 17.4%를 고쳤다. Val에서는 11.1%였으므로 옮겨 간 비율은 1.57배다(기대 범위 0.7–1.1).
- 이 중 일부는 후보를 T1 목록에서 고른 효과다. BM25 testbed에서 같은 조건(T1 top-30을 후보로 쓰고 base 점수로 정렬)을 만들면, 후보 구성만으로 T1 이득의 25%가 이미 들어간다(`results/T1_pool_check.json`: +0.016 / +0.065). Test에 옮기면 약 0.25 × 0.0327 ≈ +0.008이다.
- 이를 빼도 stack 자체의 이득은 약 +0.045, 비율 약 1.3배다. 여전히 val보다 크다. Cross-encoder 단독(#23)도 기대보다 높았던 것과 같은 방향이다(노트 23의 가능한 이유 참조).

**2. Stack 위에서 T1이 더한 몫이 작았다 (+0.0064).**
- 후보 수(K = 30)나 후보 구성 때문이 아니다. 같은 조건의 BM25 testbed에서는 T1을 다시 적용하자 +0.041이 더해졌다. 이는 T1 전체 이득(+0.065)의 64%다.
- 따라서 원인은 cross-encoder와 T1이 같은 오류를 고친다는 점이다. 두 방법 모두 "여러 query에서 높게 나오는 generic한 상품이 정답을 밀어내는" 오류를 고친다.
  - T1은 다른 query들과의 충돌을 보고 고친다.
  - Cross-encoder는 상품 text를 직접 읽어서 고친다.
  - 증거: stack만으로 top-1 공유율이 0.561 → 0.439로 줄었다.
- 같은 충돌률에서 T1이 고친 남은 오류의 비율은 2.5%(0.0064 / 0.2526)다. BM25 testbed의 9.65%의 0.26배다. C2 위에서는 0.91배였다.
- **그래도 capacity 전제는 여전히 맞다.** T1을 더해서 손해가 아니라 이득이 났다.

## 교훈
- **방법별 이득은 더해지지 않는다.** 따로 잰 이득(T1 +0.033, cross-encoder stack +0.053)을 더하면 +0.086이다. 실제 결합은 +0.060이다. 두 방법이 같은 오류를 고치기 때문이다. 결합의 효과는 결합해서 재야 한다.
- **최종 pipeline**: 1단계(B3 dense + BM25 + train-review route) → cross-encoder → 두 점수의 learning-to-rank stack → T1(CSLS → capacity Sinkhorn). Kaggle 0.487(BM25) → 0.754.
- **Val로 배운 가중치가 test에서도 작동했다.** Val의 1단계(C1)에는 route가 없고 test의 1단계(C2)에는 route가 있었지만, stack은 기대 범위보다 높게 옮겨 갔다. Parameter가 2개뿐이고 fold 사이에 안정적이었던 것이 도움이 된 것으로 본다.
