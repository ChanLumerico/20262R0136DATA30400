# 33– — M6: 상품 텍스트를 더 보는 bert-large cross-encoder (계획)

| | |
|---|---|
| 상태 | 계획 단계 (2026-12-12 작성, AWS 실행 전). 결과는 실행 후에 이 노트에 채운다 |
| 실행 | AWS SageMaker L4, `notebooks/aws_M6_itemview.ipynb`. 결합과 T1은 로컬 Mac CPU, `python -m src.stack --ce M4k100_ce,M5k100_ce,M6k100_ce --tag M6` |
| 모델 | `google-bert/bert-large-uncased` (M5와 같다. BookCorpus와 English Wikipedia로 사전학습, Amazon 데이터 없음). M5 때 내려받은 것을 쓰고, 새로 내려받는 모델은 없다 |
| 바꾼 것 | 리뷰 5개에 주는 token 예산을 320 → **224**로 줄여, 남는 자리(최대 285 token)를 상품 텍스트에 준다. 그 밖의 학습과 입력 구성은 M5와 같다. 최종 stack에는 M4, M5의 logit을 그대로 두고 M6의 logit을 네 번째 feature로 더한다 |
| 배경 | 최종 점수가 Kaggle **private** leaderboard로 매겨진다는 안내를 받아(2026-12-12) 실험을 이어 간다. 결정은 지금까지처럼 val로 하고, public 점수로 설정을 고르지 않는다 |

## 왜 (진단)
#31의 val 결과를 query와 정답 상품의 길이로 나눠 보았다(2,000 query, 집계 수치만).

**리뷰가 잘리는 것은 문제가 아니었다.** Val query의 57%는 리뷰 5개가 예산(320 word piece)을 넘어 잘린다. 그런데 긴 query일수록 오히려 잘 맞힌다.

| 리뷰 길이 (word piece) | query 수 | 정답이 top-100 안 | Stack R@10 | 정답이 목록 안일 때 M5 단독 R@10 |
|---|---|---|---|---|
| 0–160 | 160 | 0.775 | 0.594 | 0.766 |
| 160–320 | 697 | 0.882 | 0.689 | 0.758 |
| 320–480 | 450 | 0.911 | 0.731 | 0.763 |
| 480–800 | 425 | 0.922 | 0.760 | 0.783 |
| 800 이상 | 268 | 0.951 | 0.787 | 0.800 |

**상품이 잘리는 것은 문제였다.** 정답 상품 텍스트는 중앙값 276 word piece인데, 리뷰가 320을 쓰고 나면 상품에는 중앙값 189 token이 남는다. 그래서 val 정답 상품의 61%, 1단계 top-10 후보의 68%가 잘린다. 정답이 목록 안에 있을 때, cross-encoder가 1단계보다 나은 정도가 상품이 보이는 비율에 따라 크게 줄었다.

| Cross-encoder가 보는 정답 상품의 비율 | query 수 | 1단계 R@10 | M5 단독 R@10 | M5 − 1단계 |
|---|---|---|---|---|
| 전부 | 773 | 0.702 | 0.798 | **+0.096** |
| 75–100% | 321 | 0.711 | 0.793 | +0.082 |
| 50–75% | 527 | 0.713 | 0.739 | **+0.026** |
| 25–50% | 352 | 0.734 | 0.755 | +0.021 |

- 1단계(전체 텍스트를 보는 BM25와 dense)는 상품이 길수록 조금씩 잘 맞힌다. Cross-encoder는 그 이점을 따라가지 못한다. 상품 설명의 뒷부분을 보지 못하기 때문으로 본다.
- 정답 상품 길이로 나눠도 같은 경향이다(전체 query 기준). 짧은 상품(하위 20%)에서는 M5 − 1단계가 +0.129(0.600 → 0.729)이고, 긴 상품(상위 20%)에서는 0.000(0.669 → 0.669)이다.
- 참고: 긴 문서를 다루는 BERT re-ranker 연구(Dai & Callan, 2019, FirstP/MaxP)도 문서 앞부분만 보는 것의 한계를 다룬다. 여기서는 구조를 바꾸지 않고 입력 예산만 옮긴다.

## 실행 전에 고정한 것
| 항목 | 값과 이유 |
|---|---|
| 리뷰 예산 | **224 token**. 원칙: 정답 상품의 중앙값(276)이 잘리지 않고 다 들어가는 가장 큰 예산(509 − 224 = 285 ≥ 276). 결과를 보고 고른 값이 아니고, 예산을 바꿔 가며 비교하지 않는다 |
| 효과 (val, 실행 전 계산) | 정답 상품이 다 보이는 비율 38.7% → **55.7%**. 리뷰 token이 남는 비율 76.7% → 63.4%. 평균 입력 길이 485 → 467 token |
| 나머지 | M5와 같다: bert-large, 1 gold + 7 hard negative, query 16개/step, forward당 query 1개, lr 2e-5, warmup 10%, 2 epoch, `EPOCH_RULE`, val top-100 |
| 역할 | 단독으로 M5를 이기는 것이 목표가 아니다. M4, M5와 다른 것을 보는 세 번째 stack 구성원이다. M5에 M4를 더했을 때 +0.0045였던 것처럼, 서로 다른 실수를 하는 모델이 stack에 도움이 된다 |
| Gate | M5와 같은 `GATE_RULE`: M6 logit을 M4 + M5 stack에 더했을 때 2-fold val R@10이 **0.005 이상**(2,000 query 중 10개) 오를 때만 test를 채점한다. 기준선은 0.719 |
| 최종 조합 | First-stage 점수 + M4 + M5 + M6, 네 feature의 conditional logit, 그 위에 T1. 일부 구성원을 빼는 조합은 val로 고르지 않는다 |

## 시간 예상 (L4, M5의 실측 속도)
| 단계 | 예상 |
|---|---|
| 학습 2 epoch | 약 190분 |
| Val 2 × 200,000쌍 | 약 72분 |
| Test 1,985,800쌍 (gate 통과 시) | 약 6시간 |

합계는 gate를 통과하면 약 10.5시간, 통과하지 못하면 약 4.5시간이다.

## 결과
(AWS 실행 후 작성)

## 제출 전 기대
(Val 결과를 보고, Kaggle 확인 전에 작성)

## 메모
- 코드는 바꾸지 않았다(`--query-budget`은 처음부터 있던 옵션). Gate는 cross-encoder 3개에서도 동작하는 것을 가짜 점수로 확인했다(기준선 0.719 재현, 가짜 점수의 이득 +0.0005로 불통과).
- 재현: `python -m src.rerank run --exp-id M6_ce --init google-bert/bert-large-uncased --query-budget 224 --epochs 2 --epoch-select val --val-depth 100 --no-test --micro-queries 1`, `python -m src.stack --ce M4k100_ce,M5k100_ce,M6_ce --tag M6 --gate`, (통과 시) `python -m src.rerank extend --exp-id M6_ce --out-id M6k100_ce --depth 100`, 그다음 `python -m src.stack --ce M4k100_ce,M5k100_ce,M6k100_ce --tag M6`.
