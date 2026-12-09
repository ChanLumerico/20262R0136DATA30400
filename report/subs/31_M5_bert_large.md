# 31– — M5: bert-large cross-encoder를 stack에 추가 (`M5_test_C2_ce_*.csv`, 계획)

| | |
|---|---|
| 상태 | 계획 단계 (2026-12-09 작성, AWS 실행 전). 결과는 실행 후에 이 노트에 채운다 |
| 실행 | AWS SageMaker L4, `notebooks/aws_M5_large.ipynb`. 결합과 T1은 로컬 Mac CPU, `python -m src.stack --ce M4k100_ce,M5k100_ce --tag M5` |
| 모델 | `google-bert/bert-large-uncased` (`bert-large-uncased`의 정식 id, 335M parameters, 24 layers). Model card의 학습 데이터는 BookCorpus와 English Wikipedia로, 지금 쓰는 `bert-base-uncased`와 같다. Amazon 데이터는 없다 (2026-12-09 Hugging Face model card metadata로 확인). 내려받기는 2026-12-09에 승인받았고, AWS에서만 받는다 |
| 바꾼 것 | Cross-encoder의 크기만 키운다 (base 110M → large 335M). 학습 방식, hard negative, 입력 구성은 M4와 같다. 마지막 stack에는 M4의 logit을 그대로 두고 M5의 logit을 세 번째 feature로 더한다 |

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

## 결과
(AWS 실행 후 작성)

## 제출 전 기대
(Val 결과를 보고, Kaggle 확인 전에 작성)

## 메모
- 첫 실행(2026-12-10)은 모델 다운로드 단계에서 멈췄다. AWS의 huggingface_hub(transformers 5.20과 함께 설치된 1.x)에서 짧은 이름 `bert-large-uncased`로 `snapshot_download`를 부르자 HTTP 404가 났다. Mac(huggingface_hub 0.36)에서는 같은 이름이 정식 id로 연결된다. 정식 id `google-bert/bert-large-uncased`로 파일 5개를 하나씩 받도록 바꿨다(다섯 파일 모두 이 id에서 열리는 것을 metadata로 확인). 학습은 시작 전이었으므로 결과에는 영향이 없다.
- 코드 변경: `src/rerank.py`의 `extend`가 test 점수가 저장되지 않은 실행(`run --no-test`)도 받아 test를 1위부터 채점한다. `src/stack.py`는 cross-encoder 여러 개를 받고(`--ce a,b`), `--gate`로 val만 계산해 `results/<tag>_gate.json`을 쓴다. Cross-encoder가 하나일 때의 계산은 바뀌지 않았다. M4와 M4k100 stack을 다시 돌려 제출 CSV의 md5가 같은 것을 확인했다.
- 재현: `python -m src.rerank run --exp-id M5_ce --init google-bert/bert-large-uncased --epochs 2 --epoch-select val --val-depth 100 --no-test --micro-queries 1`, `python -m src.stack --ce M4k100_ce,M5_ce --tag M5 --gate`, (통과 시) `python -m src.rerank extend --exp-id M5_ce --out-id M5k100_ce --depth 100`, 그다음 `python -m src.stack --ce M4k100_ce,M5k100_ce --tag M5`. 모든 진입점에서 `set_seed(42)`를 호출한다.
