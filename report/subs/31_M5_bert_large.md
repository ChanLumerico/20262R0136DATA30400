# 31–32 — M5: bert-large cross-encoder를 stack에 추가 (`M5_test_C2_ce_*.csv`)

| | |
|---|---|
| 생성 | 계획 2026-12-09 (아래 "실행 전에 고정한 것"은 실행 전에 쓴 그대로). 실행 2026-12-10, AWS SageMaker L4 10.6시간(학습·val 4.5시간 + test 채점 6.1시간). 결합과 T1은 2026-12-12 로컬 Mac CPU |
| 실행 | AWS SageMaker L4, `notebooks/aws_M5_large.ipynb`. 결합과 T1은 로컬 Mac CPU, `python -m src.stack --ce M4k100_ce,M5k100_ce --tag M5` |
| 모델 | `google-bert/bert-large-uncased` (`bert-large-uncased`의 정식 id, 335M parameters, 24 layers). Model card의 학습 데이터는 BookCorpus와 English Wikipedia로, 지금 쓰는 `bert-base-uncased`와 같다. Amazon 데이터는 없다 (2026-12-09 Hugging Face model card metadata로 확인). 내려받기는 2026-12-09에 승인받았고, AWS에서만 받는다 |
| 바꾼 것 | Cross-encoder의 크기만 키운다 (base 110M → large 335M). 학습 방식, hard negative, 입력 구성은 M4와 같다. 마지막 stack에는 M4의 logit을 그대로 두고 M5의 logit을 세 번째 feature로 더한다 |
| Val R@10 | Cross-encoder 단독 0.683 (M4) → **0.6925** (M5). Stack(2-fold) 0.706 → **0.719**. Stack + T1(val pool 2,000) 0.7145 → **0.7165** |
| Kaggle public R@10 | #31 (stack + T1, main) **0.78648** (#29 대비 +0.0097, 새 best) · #32 (stack만) **0.77691** (#30 대비 +0.0102). 두 개 모두 제출 전 기대 범위 안 |

## 왜 (진단)
최종 제출 #29의 val 오류를 둘로 나누면 다음과 같다(2,000 query).

| | 비율 | 줄이는 수단 |
|---|---|---|
| Val R@10 (stack + T1, val pool 2,000) | 0.7145 | |
| 정답이 top-100 후보 안에 있지만 top-10 밖 | 0.184 | 후보의 순서 (re-ranker) |
| 정답이 top-100 후보 밖 | 0.102 | 1단계 retrieval |

- **순서 쪽 오류가 더 크다.** 후보를 50개에서 100개로 늘려 상한을 0.843 → 0.898로 올렸지만, 51–100위 정답 중 top-10까지 올라온 것은 19%뿐이었다(노트 29). 후보를 더 늘리는 것보다 순서를 더 잘 매기는 쪽이 남은 몫이 크다.
- **지금까지 가장 큰 개선은 re-ranker에서 나왔다.** M4 cross-encoder가 Kaggle을 +0.020 올렸다(노트 26).
- **같은 방식에서 모델만 키우는 것은 연구로 뒷받침된다.** monoBERT(Nogueira & Cho, 2019)에서 MS MARCO dev MRR@10은 BERT-base 0.347, BERT-large 0.365였다. 학습 데이터가 같은 BERT를 쓰므로 모델 규정 위험도 새로 생기지 않는다.
- **M4 학습을 더 돌리는 것은 답이 아니다.** M4는 epoch 2와 3의 cross-encoder val R@10이 0.681로 같았다. 같은 크기에서는 더 학습해도 오르지 않았다.

## 실행 전에 고정한 것
| 항목 | 값과 이유 |
|---|---|
| 학습 | M4와 같다: 1 gold + 7 hard negative (LCE), query 16개/step, lr 2e-5, warmup 10%, max_len 512, query budget 320 |
| Micro-batch | Forward 한 번에 query 1개(8 sequence). 512 token sequence 16개를 한 번에 넣으면 L4 24GB에서 메모리가 빠듯하다(추정 약 21GB). Step당 query 수는 16개로 같으므로 gradient는 M4와 같은 크기의 batch에서 나온다 |
| Epoch | 2. 시간 예산으로 정했다(M4가 epoch 2 이후 오르지 않은 것도 근거). Sweep하지 않는다 |
| Epoch 선택 | M4와 같은 규칙(`EPOCH_RULE`): epoch마다 val을 채점하고 2-fold stack의 val R@10이 가장 높은 epoch, 같으면 앞 epoch. 이번에는 val 후보 top-100으로 채점한다 |
| Gate | `GATE_RULE` (`src/stack.py`): M5 logit을 M4k100 stack에 더했을 때 2-fold val R@10(같은 fold)이 **0.005 이상**(2,000 query 중 10개) 오를 때만 test를 채점한다. Test 채점이 6시간 걸리므로, val에서 이득이 없으면 GPU 시간을 쓰지 않는다 |
| 최종 조합 | First-stage 점수 + M4 logit + M5 logit, 세 feature의 conditional logit (MLE on val), 그 위에 T1. "M5만 쓴 stack"은 진단으로만 보고하고, 둘 중 val이 높은 쪽을 고르는 선택은 하지 않는다 |

## 시간 예상 (L4, M4 속도를 parameter 비율 3.05배로 늘려 계산)
| 단계 | 내용 | 예상 |
|---|---|---|
| 학습 | 18,000 query × 8 sequence × 2 epoch, 약 25 seq/s | 약 200분 |
| Val | 2,000 × top-100 = 200,000쌍 × 2 epoch, 약 90 쌍/s | 약 75분 |
| Gate | Mac 코드와 같은 `src.stack --gate`, CPU | 1분 미만 |
| Test (gate 통과 시) | 19,858 × top-100 = 1,985,800쌍 | 약 6시간 |

노트북의 smoke test (b)가 실제 bert-large로 GPU 메모리와 속도를 먼저 잰다.

## 실행 결과
| 항목 | 예상 | 실제 |
|---|---|---|
| 학습 속도 | 약 25 seq/s | 24.9 seq/s, epoch당 96분 |
| Val 채점 (epoch마다 200,000쌍) | 약 37분 | 37분 (90 쌍/s) |
| Test 채점 (1,985,800쌍) | 약 6시간 | 6.1시간 (90 쌍/s) |
| GPU 최대 메모리 (micro-batch query 1개) | 약 13GB 이하 | 9.75 GiB / 22 GiB |
| 저장한 weights로 val 1,000쌍 재채점 | 허용치 0.1 | 최대 차이 0.0625, 평균 0.0006 (logit 표준편차 3.0) |

- 시간 예상(M4 속도 × parameter 비율)은 거의 정확했다.
- 메모리는 예상보다 적게 썼다. Micro-batch를 query 2개로 했어도 들어갔을 가능성이 크다. 그랬다면 조금 빨랐겠지만, step당 query 수가 같으므로 결과는 같다.

### Epoch별 val (2,000 query, top-100)
| Epoch | Train loss | Cross-encoder 단독 R@10 | Stack (2-fold) R@10 |
|---|---|---|---|
| 1 | 1.173 | 0.6755 | 0.708 |
| **2 (선택)** | 0.769 | **0.6925** | **0.7145** |

- 규칙대로 epoch 2를 골랐다. M4와 달리 epoch 2에서도 아직 오르고 있었다(M4는 epoch 2와 3이 0.681로 같았다). Epoch를 더 돌렸다면 더 올랐을 수 있지만, 시간 예산으로 정한 2 epoch를 바꾸지 않았다.
- Epoch 1끼리 비교하면 M5(0.6755, top-100)가 M4(0.670, top-50)보다 약간 높다. 후보 수가 달라 정확한 비교는 아니다.

### Gate (실행 전에 고정한 규칙)
| Stack (first-stage 점수 +) | 2-fold val R@10 | 가중치 (first stage, M4, M5) |
|---|---|---|
| M4 (#29의 stack) | 0.706 | 1.269, 0.634, – |
| M5만 (진단) | 0.7145 | 1.130, –, 0.711 |
| **M4 + M5** | **0.719** | 1.026, 0.269, 0.485 |

- **이득 +0.013으로 기준(0.005)을 넘어 test를 채점했다.**
- Query 단위로 보면 M4 + M5 stack만 맞힌 query가 65개, M4 stack만 맞힌 query가 39개다. 차이 +26개는 sign test로 p ≈ 0.01이라 noise로 보기 어렵다.
- 두 cross-encoder는 서로를 보완한다. M5만 쓴 stack(0.7145)에 M4를 더하면 0.719가 된다. 가중치도 M5 쪽이 크지만 M4가 0이 되지는 않았다.
- 1단계 순위별로 보면, 1단계 2–10위 정답이 top-10에 남는 비율이 0.890에서 0.912로 올랐다. 21–50위는 0.327에서 0.379로 올랐다.

### Val에서 본 T1
| Stack | Stack (in-sample) | + T1 (val pool 2,000) | T1이 새로 맞힘 / 놓침 |
|---|---|---|---|
| M4 (#29) | 0.707 | 0.7145 | 51 / 36 (+15) |
| M5만 (진단) | 0.714 | 0.7195 | 50 / 39 (+11) |
| **M4 + M5** | 0.720 | **0.7165** | 32 / 39 (−7) |

- **두 cross-encoder를 쓴 stack에서는 val의 T1(이 규모에서는 CSLS의 몫)이 처음으로 소폭 마이너스다.** −7 query는 sign test로 p ≈ 0.5라서 T1이 해롭다고 단정할 수는 없다. 다만 지금까지 val이 보여 준 T1의 근거(+0.004 ~ +0.0075)는 이번에는 없다.
- 해석(추정): CSLS는 여러 query에서 높은 점수를 받는 상품(hub)의 점수를 깎는다. 두 cross-encoder를 섞은 점수에서는 hub 성향이 이미 약해져, 깎는 쪽이 정답을 더 많이 해쳤을 수 있다.
- Test 규모에서만 작동하는 capacity 몫은 val로 잴 수 없다. Test에서 T1이 1위 상품을 공유하는 query의 비율을 0.410 → 0.234로 줄인 것은 #29(0.436 → 0.242)와 비슷하다.
- "M5만 쓴 stack + T1"(0.7195)이 val에서 더 높지만, 실행 전에 정한 대로 최종 조합은 M4 + M5다. 0.003 차이로 조합을 바꾸면 val noise에 맞추는 선택이 된다.

## Test 적용
| # | 파일 | 내용 | 비교 대상 |
|---|---|---|---|
| 31 | `M5_test_C2_ce_ltr_csls_sinkhorn.csv` | First-stage 점수 + M4 + M5 stack, 그 위에 T1 (main) | #29 (0.77681) |
| 32 | `M5_test_C2_ce_ltr.csv` | #31에서 T1을 뺀 stack만 | #30 (0.76674) |

- #31은 #29와 top-10의 83.4%가 같다(top-1은 79.4%). #29와 #26 사이(94%)보다 훨씬 많이 바뀌었다.
- T1의 β는 1.0, CSLS의 β는 0.517 (val MLE).

## 제출 전 기대 (Kaggle 확인 전에 작성)
| | 중심 / 범위 | 근거 |
|---|---|---|
| #32 stack만 | 0.779 / 0.772–0.786 | #30 + val 이득 0.013 × 전이 비율. 지금까지 cross-encoder 단독 이득은 test로 약 1.25배, stack 증분은 0.82배로 옮겨졌다 |
| #31 stack + T1 (main) | 0.784 / 0.775–0.792 | #32 + T1의 몫 |
| #31 − #32 (T1의 몫) | +0.005 / −0.002–+0.011 | #29에서는 +0.0101이었다. Val의 CSLS 몫이 +0.0075에서 −0.0035로 내려갔으므로 그보다 작게 본다. Capacity 몫은 비슷하다고 가정 |

해석 기준(미리 정함):
- #32 − #30 ≥ +0.008이면 bert-large의 val 이득이 test로 옮겨졌다고 본다.
- #31 − #32 < +0.003이면 val이 보인 대로 T1의 몫이 줄었다고 본다. 음수이면 이 조합에서는 T1을 빼는 쪽이 낫다는 증거로 기록한다.
- 최종 Select는 #29, #31, #32 중 public이 가장 높은 것이다. 차이가 0.002 안이면 val 근거가 더 강한 M5 쪽(#31 또는 #32)을 고른다.

## 결과 (Kaggle)
| | 제출 전 기대 (중심 / 범위) | Kaggle | 비교 |
|---|---|---|---|
| #31 stack + T1 (main) | 0.784 / 0.775–0.792 | **0.78648** (best) | +0.0097 (#29) |
| #32 stack만 | 0.779 / 0.772–0.786 | **0.77691** | +0.0102 (#30) |
| #31 − #32 (stack 위 T1의 몫) | +0.005 / −0.002–+0.011 | **+0.0096** | #29에서 +0.0101 |

- **두 제출 모두 범위 안이다.** 중심과의 차이는 +0.0025와 −0.0021이다.
- **bert-large의 val 이득이 test로 옮겨졌다.** #32 − #30 = +0.0102로 미리 정한 기준(+0.008)을 넘었다. Val 이득 +0.013의 0.78배로, 지금까지 stack 증분이 옮겨진 비율(0.82배)과 비슷하다.
- **T1의 몫은 줄지 않았다(+0.0096).** Val pool 2,000에서는 T1이 −0.0035였지만 test에서는 #29(+0.0101)와 거의 같은 몫이 남았다. Test의 T1 이득은 대부분 test 규모에서만 작동하는 capacity 몫에서 나온다고 본다. Val의 CSLS 몫은 test에서 T1이 할 일을 부호까지 틀리게 예측할 수 있다. 노트 26의 결론(T1은 test의 충돌률로 판단한다)과 같은 방향이다.
- **최종 Select는 #31이다.** 미리 정한 규칙대로 public이 가장 높다. #29와의 차이 0.0097은 public 절반 규모에서도 noise보다 크다고 본다. 두 개를 고를 수 있으면 두 번째는 #29가 안전하다(top-10의 83%가 같고, 다른 cross-encoder 조합이다).

## 교훈
- **같은 학습 방식에서 re-ranker를 키우는 것이 남은 오류(순서)에 맞는 수단이었다.** 오류를 나눠 보고(top-100 안 18.4%p, 밖 10.2%p) 큰 쪽을 골랐고, 이득(+0.0097)은 후보를 늘린 실험(+0.0029)보다 컸다.
- **두 cross-encoder는 서로 보완한다.** Large 하나만 쓴 stack보다 base와 large를 함께 쓴 stack이 val에서 높았다(0.7145 → 0.719). 크기가 다른 두 모델이 서로 다른 실수를 한다.
- **비싼 단계 앞에 미리 정한 gate를 두면 GPU 시간을 근거 있게 쓸 수 있다.** 이번에는 통과했지만, 실패했다면 6시간을 아꼈을 것이다.
- **비용**: GPU 10.6시간(L4)에 Kaggle +0.0097.
- **최종 pipeline**: 1단계(B3 dense + BM25 + train-review route) → T1 top-100 → cross-encoder 2개(bert-base 3 epoch, bert-large 2 epoch) → learning-to-rank stack → T1. Kaggle 0.487(BM25) → **0.786**.
- 재현: `bash scripts/run.sh`가 이 제출(#31)을 `outputs/2022320102_final.csv`로 다시 만든다. 세 모델의 출력(B3 top-100, M4k100과 M5k100 logit)은 git에서 읽고, 나머지 단계는 4개 데이터 파일에서 다시 계산한다. 결과는 제출 파일과 byte 단위로 같다(Mac CPU 3분, 2026-12-12 확인). `bash scripts/run.sh full`은 세 모델까지 다시 학습한다(L4 약 16시간, 끝까지 돌려 보지는 않았다).

## 메모
- 첫 실행(2026-12-10)은 모델 다운로드 단계에서 멈췄다. AWS의 huggingface_hub(transformers 5.20과 함께 설치된 1.x)에서 짧은 이름 `bert-large-uncased`로 `snapshot_download`를 부르자 HTTP 404가 났다. Mac(huggingface_hub 0.36)에서는 같은 이름이 정식 id로 연결된다. 정식 id `google-bert/bert-large-uncased`로 파일 5개를 하나씩 받도록 바꿨다(다섯 파일 모두 이 id에서 열리는 것을 metadata로 확인). 학습은 시작 전이었으므로 결과에는 영향이 없다.
- 코드 변경: `src/rerank.py`의 `extend`가 test 점수가 저장되지 않은 실행(`run --no-test`)도 받아 test를 1위부터 채점한다. `src/stack.py`는 cross-encoder 여러 개를 받고(`--ce a,b`), `--gate`로 val만 계산해 `results/<tag>_gate.json`을 쓴다. Cross-encoder가 하나일 때의 계산은 바뀌지 않았다. M4와 M4k100 stack을 다시 돌려 제출 CSV의 md5가 같은 것을 확인했다.
- 재현: `python -m src.rerank run --exp-id M5_ce --init google-bert/bert-large-uncased --epochs 2 --epoch-select val --val-depth 100 --no-test --micro-queries 1`, `python -m src.stack --ce M4k100_ce,M5_ce --tag M5 --gate`, (통과 시) `python -m src.rerank extend --exp-id M5_ce --out-id M5k100_ce --depth 100`, 그다음 `python -m src.stack --ce M4k100_ce,M5k100_ce --tag M5`. 모든 진입점에서 `set_seed(42)`를 호출한다.
