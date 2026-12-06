# 23 — M2: cross-encoder re-ranker (`M2_ce.csv`)

| | |
|---|---|
| 생성 | 2026-12-06, AWS SageMaker L4, `notebooks/aws_M2_reranker.ipynb` (Run All 약 93분; 본 학습·채점 73분) |
| 모델 | `bert-base-uncased` + 1-logit head (`BertForSequenceClassification`). 사전학습 데이터는 BookCorpus와 English Wikipedia이며, Amazon 데이터는 없다 |
| 후보 | Val: C1 top-50 (2,000 query). Test: T1 best(#21)의 top-30 (19,858 query, 595,740 쌍) |
| 바꾼 것 | 후보 순서를 cross-encoder 점수 하나로만 다시 매긴다 (1단계 점수, review route, T1은 쓰지 않음) |
| Val R@10 | 0.6405 → **0.6585** (+0.018). R@1 0.3005 → 0.344, MRR@10 0.397 → 0.438 |
| Kaggle public R@10 | **0.71074** (기대 0.686, 범위 0.665–0.705 위로 벗어남). C2 best(0.694)보다 높고 T1 best(0.727)보다 낮다 |

## 무엇을 했나
monoBERT 방식(Nogueira & Cho 2019)의 cross-encoder다. Review 5개(query)와 상품 text 하나를 한 sequence로 넣는다.

`[CLS] review1 | review2 | … | review5 [SEP] 상품 text [SEP]` → logit 1개 = 관련도 점수

1단계(B3 dense + BM25 fusion)가 뽑은 후보 목록 안에서만 순서를 다시 매긴다. 이 노트의 제출 파일은 cross-encoder 점수만으로 정렬한 것이다. 이 제출은 cross-encoder 단독의 효과를 재는 ablation이고, 최종 후보는 노트 24의 stack이다.

## 왜 (진단)
- **순서 문제가 크다.** C1 val에서 정답이 top-50 안에 있는 query는 84.3%인데, top-10 안에 있는 query는 64.1%다. 남은 오류의 대부분은 "후보 안에 있지만 순서가 틀린" 경우다.
- **Bi-encoder는 구조적 한계가 있다.** B3는 query와 상품을 각각 vector 하나로 압축한 뒤 dot product를 한다. Review의 특정 표현(예: 용량, 모델명, 용도)과 상품 text의 특정 token을 직접 맞춰 보지 못한다.
- **Cross-encoder는 두 text를 함께 읽는다.** 모든 층에서 query token과 상품 token이 서로 attention을 한다. 그래서 re-ranking 단계의 표준 방법으로 쓰인다(MS MARCO에서 bi-encoder보다 크게 높음). 대신 계산이 비싸서 후보 목록 안에서만 쓸 수 있다.

## 이론과 설계
- **Listwise loss (LCE, Gao et al. 2021)**: query 하나에 정답 1개와 hard negative 7개를 묶어 softmax cross-entropy를 쓴다.
  - Hard negative는 B3 top-50 ∪ BM25 top-50에서 정답을 뺀 것 중에서 epoch마다 무작위로 뽑는다(seed 42 + epoch).
  - LCE 논문의 요점: negative는 실제로 re-rank할 retriever의 후보에서 뽑아야 한다. 쉬운 random negative로 학습하면 test 때 만나는 헷갈리는 후보를 구별하지 못한다.
- **Review별 균등 truncation**: 512 token 중 query에 320 token을 준다. 그 안에서 review 5개가 예산을 똑같이 나누고, 짧은 review가 남긴 예산은 긴 review가 가져간다(water-filling).
  - 이유: C3 진단에서 test review 묶음의 1/3이 512 token을 넘었다(노트 16). 그냥 이어 붙이면 뒤쪽 review 4–5가 통째로 잘린다.
  - Review마다 앞부분이 남는다. 상품을 가리키는 표현은 review 앞부분에 많다는 가정이다(추정).
- **초기값 pilot (규칙은 실행 전에 코드에 고정)**: `bert-base-uncased`와 B3 checkpoint를 train 2,000 query로 1 epoch씩 학습해 val 1,000 query(C1 top-30)로 비교했다.
  - 규칙: val R@10이 높은 쪽을 쓴다. 단, bert보다 0.01 미만으로만 높으면 bert를 쓴다.

| Pilot (train 2,000 query) | Val R@10 (1,000 query, top-30) | 1단계 base |
|---|---|---|
| `bert-base-uncased` | **0.591** | 0.639 |
| B3 checkpoint (dense bi-encoder) | 0.429 | 0.639 |

  - 결과: `bert-base-uncased`가 크게 이겼다.
  - 해석(추정): B3는 text 하나를 vector 하나로 만드는 쪽으로 학습됐다. 두 segment를 함께 읽는 입력 형식(segment embedding, 쌍 사이의 attention)은 bert-base의 사전학습(NSP)에는 있었다. 하지만 B3의 fine-tuning에서 쓰이지 않았고, 그 사이 이 능력이 손상된 것으로 보인다.
  - 두 pilot 모두 base보다 낮았다. Train 2,000 query로는 cross-encoder가 1단계를 넘지 못한다. 아래 본 학습(18,000 query)에서는 base를 넘었다. 즉 데이터 양이 중요하다.

## 학습 과정
| 항목 | 값 |
|---|---|
| 학습 데이터 | train query 18,000개 (val 2,000개는 제외) |
| 한 step | query 16개 × (정답 1 + negative 7) = 128 sequence. micro-batch query 2개 × gradient accumulation 8 |
| Optimizer | AdamW, lr 2e-5, weight decay 0.01, warmup 10% 후 linear decay, gradient clipping 1.0 |
| 길이 | 최대 512 token (query 320 + 상품 text 나머지) |
| 정밀도 | Mixed precision (autocast), NVIDIA L4 |
| Epoch | 1 (1,125 step, 144,000 sequence) |
| 속도·시간 | 76 seq/s, 학습 31.4분. Val 채점 100,000쌍 5.9분, test 채점 595,740쌍 34.8분 (285 쌍/s) |
| Train loss (epoch 평균) | 1.238 (무작위 추측이면 ln 8 = 2.079) |

Epoch는 1로 고정했다. 시간 예산(2시간) 안에서 test 채점까지 끝내기 위해서이며, epoch 수를 고르는 sweep은 하지 않았다.

## Val 결과 (2,000 query, C1 top-50 안에서 정렬)
| | R@1 | R@10 | R@30 | MRR@10 |
|---|---|---|---|---|
| 1단계 C1 (base) | 0.3005 | 0.6405 | 0.785 | 0.3966 |
| Cross-encoder 단독 | **0.344** | **0.6585** | 0.802 | **0.4376** |

**이득이 나는 곳과 손해가 나는 곳** (figure `figures/m3_reranker.png` 오른쪽). 1단계에서의 정답 순위별로, 다시 정렬한 뒤 top-10에 든 비율이다.

| 1단계 정답 순위 | query 수 | 1단계 | Cross-encoder 단독 |
|---|---|---|---|
| 1 | 601 | 100% | 96% |
| 2–10 | 680 | 100% | 81% |
| 11–20 | 194 | 0% | **51%** |
| 21–50 | 211 | 0% | **41%** |

- Cross-encoder는 1단계가 놓친 정답(11–50위)의 절반 가까이를 top-10으로 끌어올린다.
- 대신 1단계가 이미 맞힌 정답(2–10위)의 19%를 밖으로 밀어낸다.
- 즉 두 점수는 서로 다른 오류를 낸다. 그래서 둘을 결합하는 것이 다음 단계다(노트 24).

## Test 적용
- 후보는 T1 best(#21)의 query별 top-30이다. T1은 1단계 top-100의 순서를 바꾼 것이므로, 30개는 모두 1단계 후보 안에 있다.
- Cross-encoder 점수로만 정렬했다. #21과 비교하면 top-1이 바뀐 query가 65%이고, top-10 겹침은 평균 0.546이다. 순위가 크게 바뀐다.

## 제출 전 기대 (Kaggle 확인 전에 작성)
- **추정 방법**
  - Val에서 같은 top-30 후보를 쓰면 cross-encoder 단독은 LTR stack(노트 24)보다 0.017 낮다(0.6635 vs 0.6805).
  - Test에서는 손실이 더 크다. 1단계 점수에 들어 있는 train-review route(Kaggle에서 C1 대비 +0.044)와 T1(+0.033)을 cross-encoder 단독은 쓰지 않기 때문이다.
  - 이 둘의 효과 중 일부는 후보 30개의 구성으로 남는다. route와 T1이 끌어올린 정답이 후보 안에는 있다. 절반 정도가 남는다고 본다.
  - 노트 24의 #25 기대(0.725)에서 0.017과 route 효과의 절반(0.022)을 뺀다.
- **기대: 약 0.686** (범위 0.665–0.705). T1 best(0.727)보다 낮을 것으로 예상한다.
- **해석 기준**
  - 0.705 이상: test에서 cross-encoder가 route의 신호를 생각보다 많이 대신한다.
  - 0.665 미만: test의 query(review 길이 분포가 다름, 노트 16)에서 cross-encoder가 val보다 약하다.

## 메모
- 사전학습 모델: `bert-base-uncased`(BookCorpus + English Wikipedia). Amazon 상품·review 데이터로 학습된 적이 없다(모델 카드 확인). AWS 실행은 `HF_HUB_OFFLINE=1`로 했고, 새로 내려받은 모델은 없다.
- 재현: `python -m src.rerank negatives`, `python -m src.rerank run --exp-id M2_ce --init auto` (pilot과 선택 규칙은 노트북 셀 5). 모든 진입점에서 `set_seed(42)`를 호출한다.

## 결과 (Kaggle)

| | 제출 전 기대 (중심 / 범위) | Kaggle | C2 best 대비 | T1 best 대비 |
|---|---|---|---|---|
| #23 cross-encoder 단독 | 0.686 / 0.665–0.705 | **0.71074** | +0.0168 | −0.0159 |

- **범위보다 높았다.** 1단계 점수(route 포함)와 T1 없이, cross-encoder 점수 하나로 정렬해도 C2 best를 넘었다. 단, 후보 30개는 C2와 T1이 고른 것이다.
- **Stack과의 차이는 예측대로였다.** #25(stack) − #23 = 0.0367이고, 기대에 쓴 차이(0.017 + 0.022 = 0.039)와 거의 같다. 틀린 것은 수준 자체다. Stack(#25)도 기대보다 0.022 높았다(노트 24). 즉 cross-encoder 계열 전체가 test에서 val보다 강하게 작동했다.
- **가능한 이유 (둘 다 추정)**
  - Dense 계열은 원래 Kaggle이 val보다 높았다(결론 9, B2·B3 모두 +0.024–0.029).
  - Cross-encoder는 train 상품 18,000개를 정답으로 보며 학습했다. Test 정답의 40–50%는 train 상품이므로, 이미 본 상품에서 유리할 수 있다. Val 상품은 학습에서 뺐으므로 val은 이 효과를 재지 못한다. 하지만 B2(학습 안 함)와 B3(학습함)의 val–Kaggle 차이가 같았다는 점은 이 설명에 불리하다. 지금 데이터로는 둘을 가를 수 없다.

## 교훈
- Cross-encoder 단독으로도 1단계 fusion(route 포함)을 넘는다. 하지만 최선은 단독이 아니라 1단계와의 결합이다(노트 24, 0.7474 → T1까지 0.7538).
- 초기값은 사전학습 모델(`bert-base-uncased`)이 같은 데이터로 fine-tuning한 bi-encoder(B3)보다 훨씬 좋았다. Bi-encoder 학습이 쌍 입력 능력을 손상시킨 것으로 보인다(추정).
- 학습 데이터 양이 중요하다. 2,000 query pilot은 1단계보다 낮았고, 18,000 query 본 학습은 1단계를 넘었다.
