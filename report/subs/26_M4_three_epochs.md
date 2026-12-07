# 26–28 — M4: cross-encoder 3 epoch 학습과 epoch 선택 규칙, test 후보 top-50 (`M4_*.csv`)

| | |
|---|---|
| 생성 | 2026-12-06, AWS SageMaker L4, `notebooks/aws_M4_reranker.ipynb` (Run All 2.93시간). 결합과 T1은 로컬 Mac CPU, `python -m src.stack --ce M4_ce --tag M4` (12초) |
| 모델 | M2와 같다: `bert-base-uncased` + 1-logit head. 사전학습 데이터는 BookCorpus와 English Wikipedia이며, Amazon 데이터는 없다 |
| 바꾼 것 | (1) 학습 1 → 3 epoch. Epoch마다 val을 재고, 실행 전에 코드에 고정한 규칙으로 epoch를 고른다. (2) Test 후보를 T1 best(#21) 목록의 top-30 → top-50으로 늘린다 |
| Val R@10 | Cross-encoder 단독 0.6585 → **0.681**. Stack(2-fold) 0.6885 → **0.704**. Stack + T1(val pool 2,000) 0.696 → 0.707 |
| Kaggle public R@10 | #26 (stack + T1, main) **0.77389** (M3 best 대비 +0.0201, 새 best) · #27 (stack만) **0.76634** · #28 (cross-encoder 단독) **0.73250**. 세 개 모두 제출 전 기대 범위 안 |

## 무엇을 했나
M3(노트 24)와 같은 pipeline에서 cross-encoder만 더 오래 학습했다. 결합(stack)과 T1의 방법은 그대로다. 제출 파일은 세 개다.

| # | 파일 | 내용 | 비교 대상 |
|---|---|---|---|
| 26 | `M4_test_C2_ce_ltr_csls_sinkhorn.csv` | 1단계 점수 + M4 cross-encoder의 stack, 그 위에 T1 (main) | #24 (0.75375) |
| 27 | `M4_test_C2_ce_ltr.csv` | #26에서 T1을 뺀 stack만 | #25 (0.74740) |
| 28 | `M4_ce.csv` | M4 cross-encoder 점수만으로 정렬 (ablation) | #23 (0.71074) |

## 왜 (진단)
- **남은 오류의 대부분이 순서 오류다.** M3 stack의 val에서 정답이 top-50 안에 있는 query는 84.3%인데, top-10 안에 든 query는 68.9%다. 15.4%p가 "후보 안에 있지만 순서가 틀린" 경우다.
- **M2 cross-encoder는 덜 학습된 상태였다.**
  - 1 epoch는 144,000 sequence다. monoBERT(Nogueira & Cho 2019)는 MS MARCO에서 12.8M 쌍(batch 32 × 400k iteration)을 학습했다. M2는 그 1% 정도다.
  - 노트 23의 pilot에서 학습 query를 2,000 → 18,000개로 늘리자 val이 0.591 → 0.6585로 올랐다. 데이터를 더 보는 것이 효과가 있었다.
  - Train 상품은 18,000개로 고정이다. 남은 방법은 같은 query를 다른 hard negative와 함께 여러 번 보는 것이다. Negative는 epoch마다 새로 뽑는다(seed 42 + epoch). 그래서 epoch 2, 3에서는 같은 정답을 새 경쟁 후보들과 비교하게 된다.
- **Epoch 수는 sweep하지 않는다.** 3 epoch는 시간 예산(약 3시간)으로 정했다. 몇 번째 epoch를 쓸지는 실행 전에 규칙으로 고정했다(아래).
- **Test 후보를 50개로 늘린 이유.** M3의 test 후보는 30개였다. M2 실행의 시간 예산(2시간) 안에서 test 채점을 끝내기 위해서였다. Val에서 stack은 1단계 21–50위의 정답도 28% 올렸으므로(노트 24), 31–50위가 후보에 없으면 그만큼 놓친다. 이번에는 test 채점에 1시간을 배정했다.

## 학습 과정
| 항목 | 값 |
|---|---|
| 학습 데이터 | train query 18,000개 (val 2,000개는 제외). M2와 같다 |
| 한 step | query 16개 × (정답 1 + negative 7) = 128 sequence. micro-batch query 2개 × gradient accumulation 8 |
| Optimizer | AdamW, lr 2e-5, weight decay 0.01, gradient clipping 1.0 |
| Schedule | 전체 3,375 step의 10%(337 step) warmup, 그 뒤 epoch 3 끝까지 linear decay |
| Epoch | 3 (epoch당 1,125 step, 합계 432,000 sequence) |
| Hard negative | B3 top-50 ∪ BM25 top-50에서 정답을 뺀 것. Epoch마다 다시 뽑는다 |
| 속도·시간 | 학습 31.7분/epoch (75.5 seq/s). Val 채점 100,000쌍 6.1분/epoch. Test 채점 992,900쌍 60.0분 (276 쌍/s) |
| Epoch 선택 규칙 | Epoch마다 val 후보를 채점하고, 2-fold stack의 val R@10이 가장 높은 epoch를 쓴다. 같으면 앞 epoch. (`src/rerank.py`의 `EPOCH_RULE`, 실행 전에 commit 300a62a에 고정) |

| Epoch | Train loss | Val R@10, cross-encoder 단독 | Val R@10, stack (2-fold) |
|---|---|---|---|
| M2 (1-epoch schedule) | 1.238 | 0.6585 | 0.6885 |
| 1 | 1.294 | 0.670 | 0.692 |
| 2 | 0.888 | **0.681** | 0.7015 |
| 3 (선택) | 0.703 | **0.681** | **0.704** |

(figure `figures/m4_training.png`)

- **Train loss는 계속 내려갔지만, val은 epoch 2에서 거의 멈췄다.** Cross-encoder 단독은 epoch 2와 3이 같고, stack은 +0.0025다. 4 epoch 이상은 이득이 작을 것으로 본다. 학습 데이터에 맞추기 시작한 신호로 보이지만, val이 떨어지지는 않았다.
- **Epoch 1끼리 비교해도 M4가 높다(0.670 vs 0.6585).** 두 실행의 epoch 1은 같은 query 순서와 같은 negative를 쓴다(seed 42 + 1). 다른 것은 learning rate schedule뿐이다. M4의 epoch 1은 lr이 아직 높은 상태에서 끝났고, train loss는 오히려 높다(1.294 vs 1.238). Val 차이 0.0115는 2,000 query에서 noise 범위에 가깝다. 그래서 해석하지 않는다.
- **규칙에 따라 epoch 3을 골랐다.** Epoch 2와 3의 차이(0.0025)는 query 5개 차이라 noise 수준이다. 사전 규칙이 없었다면 고르는 과정 자체가 val에 맞추는 선택이 됐을 것이다.

## Val 결과 (2,000 query, C1 top-50)
| | R@1 | R@10 | R@30 | MRR@10 |
|---|---|---|---|---|
| 1단계 C1 | 0.3005 | 0.6405 | 0.785 | 0.3966 |
| M2 cross-encoder 단독 (#23) | 0.344 | 0.6585 | 0.802 | 0.4376 |
| **M4 cross-encoder 단독 (#28)** | **0.3635** | **0.681** | 0.807 | **0.457** |
| M3 stack (2-fold) | 0.3715 | 0.6885 | 0.8095 | 0.4668 |
| **M4 stack (2-fold)** | **0.389** | **0.704** | 0.8155 | **0.4858** |
| M4 stack + T1 (val pool 2,000, K = 50, in-sample) | 0.3905 | 0.707 | 0.8145 | 0.4888 |

**1단계 정답 순위별로, 다시 정렬한 뒤 top-10에 든 비율**

| 1단계 정답 순위 | query 수 | M2 단독 | M4 단독 | M3 stack | M4 stack |
|---|---|---|---|---|---|
| 1 | 601 | 96% | 97% | 100% | 100% |
| 2–10 | 680 | 81% | 83% | 91% | 90% |
| 11–20 | 194 | 51% | **61%** | 51% | **61%** |
| 21–50 | 211 | 41% | 46% | 28% | **35%** |

- 이득은 1단계가 놓친 정답(11–50위)에서 나온다. 1단계가 맞힌 정답을 지키는 정도는 그대로다.
- **Stack 가중치**: $(w_s, w_c)$ = (1.289, 0.613), fold별 (1.250, 0.612)과 (1.329, 0.614). M3(1.428, 0.780)보다 $w_c$가 작다. 하지만 M4 logit의 query 안 표준편차가 커져서(1.54 → 2.11) 실제 기여는 오히려 커졌다. 점수 변동에서 cross-encoder가 차지하는 몫이 0.66 → 0.70이 됐다.

**Val에서 두 변화의 효과를 나눠 본다** (stack, 2-fold, R@10). Test 설정은 M3가 (M2, top-30), M4가 (M4, top-50)이다.

| | 후보 top-30 | 후보 top-50 |
|---|---|---|
| M2 stack | 0.681 (M3의 test 설정) | 0.6885 |
| M4 stack | 0.6935 | 0.704 (M4의 test 설정) |

- **모델 효과** (top-30에서 M2 → M4): +0.0125. Query 단위 bootstrap 95% 구간은 [+0.002, +0.0225]이고, 66개를 새로 맞히고 41개를 잃었다. Cross-encoder 단독으로는 +0.0155 [+0.0045, +0.027]이다.
- **후보 수 효과** (M4에서 top-30 → top-50): +0.0105. 새로 맞힌 36개 중 34개가 1단계 31–50위의 정답이다. 잃은 것은 15개다. Cross-encoder 단독은 +0.002뿐이다(49개를 얻고 45개를 잃음). 1단계 점수가 없으면 후보가 늘어난 만큼 헷갈리는 후보도 늘기 때문이다.

**Stack 위 T1의 몫이 val에서 거의 사라졌다.**

| Val pool 2,000 | K = 30 | K = 50 |
|---|---|---|
| M3 stack → + T1 | +0.0095 | +0.0100 |
| M4 stack → + T1 | +0.0005 | +0.0020 |

- K와는 거의 무관하고, cross-encoder가 바뀐 효과다. Val pool에서는 capacity 제약이 거의 걸리지 않으므로, 이 몫은 주로 CSLS(hub 보정)의 몫이다.
- 해석: 더 학습한 cross-encoder가 CSLS가 고치던 오류(여러 query에서 높게 나오는 generic 상품)를 스스로 고친다. 노트 24의 결론(cross-encoder와 T1은 같은 오류를 고친다)과 같은 방향이고, 그보다 더 강하다.
- β는 1.000이었다. Stack 가중치를 같은 top-50 목록에서 같은 softmax likelihood로 맞췄기 때문에, 추가 온도의 MLE가 1이 되는 것은 예상대로다(M3는 K = 30으로 잘라서 1.014).

## Test 적용
- 후보: T1 best(#21)의 query별 top-50 (992,900쌍). 50개 모두 C2 best의 top-100 안에 있다(코드에서 확인).
- 1단계 점수: 같은 상품의 C2 best fused 점수. Stack 가중치는 위의 val 학습값을 그대로 쓴다.
- T1: pool은 test query 19,858개의 top-50이다. β = 1.000 (CSLS 점수에서 0.527).

| | top-1 공유율 | 서로 다른 top-1 | #21(T1 best)과 top-10 겹침 | #24(M3 best)와 top-1 같음 | #24와 top-10 겹침 |
|---|---|---|---|---|---|
| #25 M3 stack | 0.439 | 14,646 | 0.671 | – | – |
| #24 M3 stack + T1 | 0.246 | 17,320 | 0.691 | – | – |
| #23 M2 단독 | 0.389 | 15,425 | 0.546 | – | – |
| #28 M4 단독 | 0.371 | 15,647 | 0.477 | – | – |
| #27 M4 stack | 0.435 | 14,713 | 0.615 | 0.634 | 0.703 |
| #26 M4 stack + T1 | 0.244 | 17,315 | 0.649 | 0.753 | 0.794 |

- M4 stack의 test top-1 공유율(0.435)은 M3 stack(0.439)과 거의 같다. Val과 달리 test에서는 hub 충돌이 여전히 많이 남아 있다. Test 규모(19,858 query)에서만 작동하는 capacity 제약의 몫은 val로 잴 수 없다.
- #26과 #24는 top-1의 75%가 같다. 큰 변화가 아니라, 같은 pipeline 안에서 순서를 다듬는 변화다.

## 제출 전 기대 (Kaggle 확인 전에 작성)
기준은 M3의 Kaggle 점수다. Val에서 나눈 두 효과에 각각 test로 옮겨 가는 비율을 곱해서 더한다.

- **모델 효과의 이동 비율: 0.8 / 1.2 / 1.6** (하한 / 중심 / 상한)
  - Cross-encoder 계열의 이득은 지금까지 test에서 val의 1.3–1.6배로 나타났다(노트 23, 24).
  - 하한을 0.8로 둔 이유: 추가로 고친 오류는 test에서 route와 T1이 이미 고친 오류와 더 많이 겹칠 수 있다.
- **후보 수 효과의 비율: 0.4 / 0.7 / 1.0**
  - Test 후보는 T1 목록이다. C1(val 0.6405)보다 훨씬 좋은 목록이다(Kaggle 0.727). 그래서 31–50위에 있는 정답의 비율은 val C1의 5.8%보다 작을 것으로 본다.
- **#27 (stack만)**: 0.7474 + 0.0125 × {0.8, 1.2, 1.6} + 0.0105 × {0.4, 0.7, 1.0} = 0.762 / **0.770** / 0.778. **기대 약 0.770** (범위 0.760–0.778).
- **#26 (stack + T1, main)**: #27 + T1의 추가 몫.
  - M3에서 이 몫은 Kaggle +0.0064였다.
  - 이번에는 val에서 CSLS의 몫이 사라졌으므로 더 작을 것으로 본다. 다만 test의 top-1 공유율이 M3와 같아서, test 규모의 capacity 몫은 남을 수 있다.
  - 추가 몫 {−0.002, +0.003, +0.007}. **기대 약 0.773** (범위 0.758–0.785). M3 best(0.754)보다 높은 새 best를 기대한다.
- **#28 (cross-encoder 단독)**: 0.7107 + 0.0155 × {0.8, 1.2, 1.6} + 후보 수 효과 {−0.004, −0.001, +0.002}.
  - 후보 수 효과는 val에서도 거의 0이었고, test의 31–50위에는 정답이 더 적으므로 약간 음수로 둔다.
  - **기대 약 0.728** (범위 0.719–0.738). T1 best(0.727)와 비슷한 수준이다.
- **해석 기준**
  - #27 − #25 < +0.008: val의 모델 효과가 test로 옮겨 가지 않았다. Val 구간의 하한이 +0.002라서 이것도 가능한 결과다.
  - #26 < #27: 더 학습한 cross-encoder 위에서는 T1이 오히려 손해다. Val에서 본 "T1 몫의 소멸"이 test에서도 일어났다는 뜻이다.
  - #28 ≥ #25 (0.747): cross-encoder 하나가 1단계 점수와 결합한 M3 수준까지 왔다(가능성 낮음).
- **위험**
  - Route의 가중치(w=0.3, τ=4)는 cross-encoder 없이 Kaggle로 고른 값이다. 다시 고르지 않았다(노트 24와 같음).
  - Test 후보는 T1 목록의 top-50이다. 51–100위의 정답은 올라올 수 없다.

## 메모
- 사전학습 모델: `bert-base-uncased`(BookCorpus + English Wikipedia, 노트 23과 같음). AWS 실행은 `HF_HUB_OFFLINE=1`로 했고, 새로 내려받은 모델은 없다. 외부 데이터·API를 쓰지 않았다.
- AWS 실행 기록의 `git.dirty = true`는 노트북이 실행 중에 `results/aws_env_M4.json`과 결과 파일을 만들기 때문이다. 코드는 commit 300a62a 그대로다(M2와 같은 방식).
- 재현: `python -m src.rerank run --exp-id M4_ce --init bert-base-uncased --epochs 3 --epoch-select val --test-depth 50` (hard negative는 `python -m src.rerank negatives`), 그다음 `python -m src.stack --ce M4_ce --tag M4`. 모든 진입점에서 `set_seed(42)`를 호출한다.
- 선택된 checkpoint는 AWS의 `checkpoints/M4_ce/final`에 있다(git에는 올리지 않음).

## 결과 (Kaggle)

| | 제출 전 기대 (중심 / 범위) | Kaggle | M3 대응 제출 대비 | T1 best(#21) 대비 |
|---|---|---|---|---|
| #26 stack + T1 (main) | 0.773 / 0.758–0.785 | **0.77389** (best) | +0.0201 (#24) | **+0.0472** |
| #27 stack만 | 0.770 / 0.760–0.778 | **0.76634** | +0.0189 (#25) | +0.0397 |
| #28 cross-encoder 단독 | 0.728 / 0.719–0.738 | **0.73250** | +0.0218 (#23) | +0.0059 |
| #26 − #27 (stack 위 T1의 몫) | +0.003 / −0.002–+0.007 | **+0.0076** | M3: +0.0064 | |

- **세 제출 모두 범위 안에 들어왔다.** 중심과의 차이는 각각 +0.001, −0.004, +0.005다. M3 때(두 오차가 0.022씩 상쇄)보다 예측이 맞았다. 앞선 두 번의 실제 이동 비율을 반영해 범위를 잡았기 때문이다.
- **#26은 C2 best 오류의 26.1%를 고쳤다** (0.694 → 0.774). Cross-encoder를 더 학습하고 후보를 늘린 것만으로 Kaggle +0.020을 얻었다.

**1. 단독과 stack의 이동 비율이 달랐다.**
- 각각의 test 설정끼리 val 이득을 비교했다. 단독은 (M2, top-30) 0.6635 → (M4, top-50) 0.681이고, stack은 0.681 → 0.704다.

| | Val 이득 | Kaggle 이득 | 비율 |
|---|---|---|---|
| Cross-encoder 단독 (#28 − #23) | +0.0175 | +0.0218 | 1.25 |
| Stack (#27 − #25) | +0.023 | +0.0189 | 0.82 |

- 단독은 이전처럼 val보다 크게 옮겨 갔다(노트 23의 1.3–1.6배와 비슷하다).
- Stack은 val보다 작게 옮겨 갔다. Test의 1단계 점수에는 route가 들어 있다. 더 학습한 cross-encoder가 새로 고친 오류의 일부는 route가 이미 고친 오류였을 것이다(추정). Val의 1단계(C1)에는 route가 없어서 이 겹침이 보이지 않는다.
- 다른 설명도 가능하다. 후보 수 효과(val +0.0105)가 test에서 더 작았을 수 있다. T1 목록의 31–50위에는 정답이 적기 때문이다. Test에서는 두 효과를 나눌 수 없다.

**2. Val에서 사라진 T1의 몫이 test에서는 남았다 (+0.0076).**
- Val pool 2,000에서는 +0.002였다. 그래서 중심 기대를 M3의 절반(+0.003)으로 낮췄는데, 실제로는 M3(+0.0064)보다 조금 컸다.
- 해석: val에서 사라진 것은 CSLS(hub 보정)의 몫이었다. Test 규모에서 작동하는 capacity 제약(상품 하나는 최대 한 query의 정답)의 몫은 남아 있었다. 근거는 test에서 stack의 top-1 공유율이 M3와 같았다는 점이다(0.435 vs 0.439). 충돌이 그대로 남아 있었으므로 capacity 제약이 고칠 것도 남아 있었다.
- K = 30 → 50도 T1에 유리했을 수 있다. BM25 testbed에서도 K가 클수록 T1 이득이 컸다(`results/T1_pool_check.json`: K = 30에서 +0.051, K = 100에서 +0.065).
- **교훈: T1의 몫은 val pool로 예측하지 말고, test의 충돌률로 예측해야 한다.** 노트 21에서 세운 원칙(test 규모의 효과는 val로 잴 수 없다)을 이번 기대에서 지키지 못했다. 위험 항목에는 적었지만 중심값에는 반영하지 않았다.

## 교훈
- **Cross-encoder를 더 학습하면 val과 test 모두 오른다.** 1 → 3 epoch(144k → 432k sequence)로 단독 Kaggle +0.022, 최종 pipeline +0.020이다. 다만 val은 epoch 2에서 거의 멈췄으므로, 같은 데이터로 더 학습해도 얻을 것은 적다.
- **Epoch 선택 규칙을 실행 전에 고정한 것이 의미가 있었다.** Epoch 2와 3의 val 차이는 query 5개였다. 사후에 고르면 val에 맞춘 선택이 된다.
- **Stack 단계의 val 이득은 이번에는 test에서 줄었다(0.82배).** 이전 두 번(1.3–1.6배)과 다르다. Route와의 겹침을 val로 잴 수 없다는 한계가 여기서도 나타났다.
- **최종 pipeline(현재)**: 1단계(B3 dense + BM25 + train-review route) → T1 top-50 → cross-encoder(3 epoch) → learning-to-rank stack → T1. Kaggle 0.487(BM25) → 0.774.
