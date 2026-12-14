# 33– — Q1: Qwen3-Reranker를 우리 데이터로 fine-tune한 cross-encoder (계획과 pilot)

| | |
|---|---|
| 상태 | Pilot(zero-shot) 완료, 2026-12-13. Q1 학습과 val은 RunPod A40에서 2026-12-13 16:50–23:45 KST(415분), **gate 통과(+0.0415)**. Test top-100 채점은 2026-12-13 23:45 – 12-14 05:31 KST(1,985,800쌍, 20,597초, 96쌍/s; 저장된 val logit 1,000쌍 재채점 차이 최대 0.027). 점수는 #38(노트 38)부터 쓰인다. 같은 weights로 101–200위도 채점(노트 39) |
| 실행 | Pilot: Mac Studio(M4 Max, MPS), `python -m src.qwen_pilot rerank|embed`. Q1: RunPod A40, `bash scripts/run_q1_pod.sh`. Hard negative: Mac Studio, `bash scripts/prep_negatives_mps.sh`. 결합과 T1은 로컬 CPU |
| 모델 | `Qwen/Qwen3-Reranker-0.6B` (Q1, pilot), `Qwen/Qwen3-Embedding-0.6B` (pilot만) |
| 모델 확인 | 과제 지침(p.2): 공개 사전학습 모델은 Amazon 상품 데이터로 fine-tune되지 않았어야 하고, 확인 책임은 학생에게 있다. 두 모델의 fine-tune 데이터(arXiv 2506.05176, Table 6): MS MARCO, NQ, HotpotQA, NLI, DuReader, T2-Ranking, SimCLUE, MIRACL, MLDR, Mr.TyDi, Multi-CPR, CodeSearchNet "etc." + Qwen3로 만든 합성 데이터. Amazon 데이터셋은 이름이 없다. 다만 목록이 "etc."로 끝나 전부 확인할 수는 없었고, Multi-CPR에는 중국어 전자상거래 분야가 있다(Amazon 아님, 원문으로는 확인하지 못함). 기반 모델 Qwen3의 사전학습 데이터는 공개되지 않은 웹 데이터다 |
| 배경 | 최종 점수는 Kaggle private leaderboard로 매겨진다. AWS 예산이 소진되어(노트 32a) GPU는 Mac Studio와 대여 GPU(RunPod)로 옮겼다 |

## 왜
- 지금 stack의 cross-encoder는 둘 다 BERT다(M4 base, M5 large). M6(노트 32a)는 M5와 같은 모델이라 logit 상관이 0.904였고, stack 이득이 +0.0075에 그쳤다. **사전학습이 전혀 다른 모델**이면 다른 실수를 해서 stack에 더 보탤 수 있다.
- Qwen3는 대규모 웹 데이터로 사전학습한 decoder LLM이다. 상품명, 브랜드, 사양 같은 지식을 BERT보다 많이 가질 것으로 본다. Qwen3-Reranker는 그 위에 일반 검색 데이터로 relevance 판단을 학습한 모델이다.
- LLM 기반 reranker를 in-domain으로 fine-tune하면 BERT cross-encoder보다 강하다는 결과가 있다(RankLLaMA, Ma et al. 2023).

## Pilot: zero-shot (학습 없이)
같은 query와 후보에서 지금 stack(1단계 + M4 + M5, 2-fold)에 feature 하나를 더했을 때를 비교했다. 기준은 M5·M6와 같은 +0.005.

| | Query | 후보 | 1단계 | M5 단독 | 새 feature 단독 | Stack | Stack + 새 feature | 이득 |
|---|---|---|---|---|---|---|---|---|
| QR0: Qwen3-Reranker-0.6B, yes/no log-odds | val 500 (seed 42) | top-30 | 0.652 | 0.694 | 0.630 | 0.710 | 0.708 | **−0.002** (6 대 7) |
| QE0: Qwen3-Embedding-0.6B, cosine | val 2,000 | top-100 | 0.6405 | 0.6925 | 0.5385 | 0.719 | 0.7185 | **−0.0005** (32 대 33) |

- **두 zero-shot 신호 모두 stack에 보탬이 없었다.** Reranker 단독(0.630)은 1단계(0.652)보다도 낮다. 일반 검색으로 학습된 모델은 "리뷰 5개가 어떤 상품에 대한 것인가"라는 이 과제의 기준을 모른다.
- 제출 전 예상(단독 0.60–0.66, stack +0.005 – +0.015)은 단독 점수만 맞았다.
- Zero-shot이 약하다는 것이 fine-tune해도 약하다는 뜻은 아니다. bert-base도 학습 전에는 쓸모없었다가 fine-tune 후 0.683이 되었다(M4). 그래서 다음 단계는 fine-tune이다.
- 속도(Mac Studio, fp16): reranker 5.9쌍/s(평균 657 token), embedding 상품 44,365개 44분. Test top-30만 채점해도 약 28시간이라, fine-tune과 채점은 대여 GPU에서 한다.
- 재현: `python -m src.qwen_pilot rerank --n 500 --depth 30`, `python -m src.qwen_pilot embed` → `results/QR0_pilot.json`, `results/QE0_pilot.json`.

## Q1: 실행 전에 고정한 것
| 항목 | 값과 이유 |
|---|---|
| 모델 | `Qwen/Qwen3-Reranker-0.6B`. 4B/8B는 대여 GPU에서도 test 채점 비용이 커서 0.6B로 시작한다 |
| 점수 | 모델 카드의 prompt(system + `<Instruct>` + `<Query>` 리뷰 5개 + `<Document>` 상품) 다음 token의 logit(yes) − logit(no). 마지막 hidden state에 "yes", "no" 두 행만 곱해 계산한다(전체 vocabulary 투영 없이 같은 값: 차이 6.7e-6) |
| 학습 | M4/M5와 같다: query당 정답 1 + hard negative 7, listwise softmax loss, query 16개/step, warmup 10%, 2 epoch, 매 epoch 뒤 val top-100 채점, `EPOCH_RULE`로 epoch 선택 |
| 입력 길이 | 최대 768 token, 리뷰 몫 384(M4/M5는 512 중 320). M6에서 리뷰 token이 상품 설명 뒷부분보다 중요했으므로 리뷰에 더 준다. 상품에는 최소 약 300 token이 남는다 |
| lr | 1e-5(BERT의 절반). 이미 학습된 reranker를 이 과제에 맞추는 것이므로 처음부터 학습할 때보다 작게 둔다 |
| Hard negative | B3 가중치가 AWS에 남아 B3 recipe를 Mac Studio에서 다시 학습했다(B3s, val R@10 0.571; 원래 B3는 0.5805). B3s top-50 ∪ BM25 top-50, 두 목록의 겹침 0.346 |
| Gate | `GATE_RULE` 그대로: Q1을 M4 + M5 stack에 더했을 때 2-fold val R@10이 **0.005 이상** 오를 때만 test top-100을 채점한다. 기준선 0.719 |
| 최종 조합 | 1단계 + M4 + M5 + Q1, 네 feature의 conditional logit, 그 위에 T1(#33). T1을 뺀 stack(#34)은 ablation |
| 코드 | `src/rerank.py`에 `QwenCE`, `QwenPieces`를 더했다. BERT 경로는 바뀌지 않는다(tiny 모델 smoke로 확인). Mac Studio(fp32)에서 소규모로 학습 → 저장 → 다시 불러 같은 logit 재현(차이 0.0) → test 채점까지 확인했고, A40에서도 같은 순서로 fp16 + compile 설정을 확인했다(재현 차이 최대 0.040, 허용 0.1) |

## 시간과 비용 (A40 실측, 2026-12-13)
처음에는 L4 실측에서 환산해 9–12시간, 약 $5로 봤다. Pod에서 재 보니 A40은 이 모델에서 GPU 사용률 92–100%인데도 학습 7.7 seq/s, 채점 39.5쌍/s(bf16 autocast)였다. Hidden 크기 1024인 작은 모델이라 RMSNorm, SiLU, RoPE 같은 element-wise 연산 비중이 크기 때문이다. 이대로면 약 24시간이 걸린다. 그래서 속도만 바꾸는 옵션 두 개를 더했다. Loss, step당 query 16개, 입력은 그대로다.

| 옵션 | 효과 (A40, 합성 입력 768 token) |
|---|---|
| `--compile on` (`torch.compile`) | 학습 7.7 → 13.6 seq/s (micro-batch 16 seq) |
| `--score-half on` (채점 때 반정밀도 가중치 사본, compile과 함께) | 채점 39.5 → 84쌍/s |
| `--micro-queries 2` | 한 번에 query 2개(16 seq). Gradient 누적이라 계산은 같다 |

**정밀도: bf16 대신 fp16 (`--amp-dtype fp16`).** CUDA smoke에서 다시 불러온 가중치가 저장된 val logit을 재현하지 못했다(최대 차이 0.19, 허용 0.1). 원인을 하나씩 갈라 봤다(같은 가중치, val 1,000쌍, fp32 기준).

| 채점 방식 | fp32와 상관 | 평균 |차이| | top-10 겹침 |
|---|---|---|---|
| fp32, batch 1(padding 없음) | 1.00000 | 0.000 | 1.00 |
| bf16 autocast / bf16 가중치 / bf16 + compile | 0.955–0.956 | 1.43–1.47 | 0.77–0.78 |
| fp16 autocast / fp16 가중치 / fp16 + compile | 0.99999 | 0.015–0.017 | — |

Padding과 compile은 무관했고, bf16의 짧은 가수부(7 bit)가 원인이었다. 모델 카드도 fp16으로 실행한다. 그래서 학습은 fp16 autocast와 loss scaling으로, 채점은 fp16 가중치로 한다. fp16에서는 batch 구성이 달라도 최대 차이가 0.027이었다. 또 yes/no 두 logit을 반정밀도로 반올림한 뒤 빼면 오차가 커지므로, 마지막 내적은 항상 fp32로 (row_yes − row_no)와 한 번에 계산한다. MPS/CPU fp32에서는 값이 같다. BERT 경로(M4/M5)의 기본값(bf16)은 그대로다.

| 단계 | 예상 |
|---|---|
| 학습 2 epoch (18,000 query × 8 seq) | 약 6시간 |
| Val 2 × 200,000쌍 | 약 1.3시간 |
| Test 1,985,800쌍 (gate 통과 시) | 약 6.3시간 |

합계 약 13.5시간, RunPod A40($0.60/h)으로 약 $8. Gate를 통과하지 못하면 약 7.5시간, 약 $4.5.

`transformers` 5는 CUDA에서 Hugging Face Hub의 compute kernel을 받아 모델에 끼우는 것이 기본이다. 외부 코드를 받지 않고 CUDA, MPS, CPU에서 같은 PyTorch 연산을 쓰도록 `src/common.py`에서 `USE_HUB_KERNELS=NO`로 끈다. Mac Studio 실행은 원래 kernel을 받지 않았다(캐시에 없음).

## 제출 전 기대 (Q1 실행 전에 작성, 2026-12-13)
| | 중심 / 범위 | 근거 |
|---|---|---|
| Q1 단독 val R@10 | 0.70 / 0.66–0.74 | M5(0.6925)와 비슷하거나 조금 높다. 0.6B decoder는 bert-large보다 크고 사전 지식이 많지만, 우리 학습 데이터는 18k query로 적다 |
| Stack 이득 (val) | +0.010 / +0.000 – +0.020 | 다른 사전학습에서 오는 다양성. M5 추가 때 +0.013, M6 +0.0075 |
| #33 stack + T1 (gate 통과 시) | 0.795 / 0.787–0.803 | #31(0.78648) + val 이득 × 0.8(지금까지 stack 증분이 test로 옮겨진 비율) |

## 결과 (validation)
| | Epoch 1 | Epoch 2 (선택) |
|---|---|---|
| Train loss (epoch 평균) | 0.857 | 0.435 |
| 학습 시간 | 173분 (13.9 seq/s) | 171분 (14.0 seq/s) |
| Q1 단독 val R@10 | 0.7415 | 0.7410 |
| 1단계 + Q1 stack (2-fold) | 0.7535 | **0.7550** |

`EPOCH_RULE`(stack 2-fold 최대)로 epoch 2를 골랐다. Val 채점은 epoch마다 200,000쌍, 약 35분(96쌍/s)이었다.

| Val R@10 (V1, 같은 C1 top-100) | R@1 | R@10 |
|---|---|---|
| 1단계 (C1) | 0.3005 | 0.6405 |
| M4 (bert-base) 단독 | 0.364 | 0.683 |
| M5 (bert-large) 단독 | 0.362 | 0.6925 |
| **Q1 (Qwen3-Reranker-0.6B fine-tune) 단독** | **0.4255** | **0.741** |
| Stack: 1단계 + M4 + M5 (#31) | — | 0.719 |
| **Stack: 1단계 + M4 + M5 + Q1** | — | **0.7605** |

- **Gate**: +0.0415 (기준 +0.005) → 통과. Test top-100 채점을 시작했다. 다시 불러온 가중치가 저장된 val logit을 재현하는지 확인했다(1,000쌍, 최대 차이 0.027, 허용 0.1).
- **기대와 비교**: Q1 단독 0.741은 예상 범위(0.66–0.74)의 위 끝이다. Stack 이득 +0.0415는 예상 범위(+0.000 – +0.020)를 크게 넘었다. M5를 더했을 때(+0.013)의 3배다.
- Q1 하나(0.755, 1단계와 stack)가 M4 + M5 stack(0.719)보다 높다. Zero-shot에서는 1단계보다도 낮았던 모델(0.630, top-30)이 fine-tune 후 가장 강한 feature가 되었다. 사전학습이 다른 모델이 BERT와 다른 실수를 한다는 가설과 맞는다. 다만 Q1이 BERT보다 크고(0.6B) 입력도 길다(768 token, 리뷰 384)는 차이도 함께 있어서, 이득을 사전학습 차이 하나로 돌릴 수는 없다.
- R1 stack(노트 35)에 Q1을 더하면 val 평균이 0.7592 → 0.7960이다(노트 37 표).
