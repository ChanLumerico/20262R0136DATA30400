# 44 — N: 규칙 검토 결과 Qwen3-Reranker(Q1)를 빼고, #43과 같은 구조로 최종 제출을 다시 만듦

| | |
|---|---|
| 상태 | 2026-12-17 규칙 검토 → 실행: `src/route_stack.py --ce M4k100_ce,M5k100_ce --r2r R2u230_r2r --lists ... --regime --r2r-center`(N2), `--regime` 없이(N2s), 로컬 CPU 각 2분. `run.sh` 재현은 clone과 같은 tree에서 byte 단위로 같음(Mac Studio CPU 4분). 12-19 Kaggle 0.83180, 최종 선택 |
| Base | #43 (`H1_test_route_ltr_csls_sinkhorn.csv`, Kaggle 0.86111). 230개 후보 목록, feature, regime gate, R2 centering, T1은 그대로 |
| 바꾼 것 | Cross-encoder 셋 중 Q1(Qwen3-Reranker-0.6B)을 뺀다. M4·M5는 top-100만 채점했으므로, 101–230위는 1단계 점수, R2와 train-review feature만으로 순위를 매긴다(`ce_short` 표시). 후보 목록을 cross-encoder 파일 대신 `--lists`로 받도록 `route_stack`에 옵션을 더했다 |

## 왜 (규칙 검토)
과제 규칙(final_project.pdf 2쪽)은 공개 pretrained model을 쓰되 Amazon 상품 데이터로 fine-tuning되지 않았는지 학생이 직접 확인하라고 한다. 수업 Q&A 게시판의 TA 답변 두 개가 이 기준을 구체화했다.

- **12-11:** "규칙 준수를 확인할 만큼 학습 데이터가 공개 문서로 남아 있는 모델만 쓴다. 충분한 근거를 찾지 못하면 쓰면 안 된다." 질문 대상은 Qwen3-Embedding-0.6B였고, 질문자는 기술 보고서에 데이터셋 전체 목록이 없다고 적었다. 같은 답변에서 "GPT-4o mini 말고는 LLM을 쓸 수 없다. 자기 GPU에서 돌리는 생성형 LLM도 안 된다"고 했다.
- **12-14:** 공식 model card나 논문에 적힌 fine-tuning 데이터에 Amazon 데이터가 없으면 써도 된다(all-mpnet-base-v2 허용).

Qwen3-Reranker-0.6B의 공식 문서를 다시 읽었다.

- **Model card**(Hugging Face): 학습 데이터를 적지 않았다. `base_model`은 Qwen3-0.6B-Base다.
- **기술 보고서**(arXiv:2506.05176): reranker는 supervised fine-tuning만 거친다(3.2절). Table 6의 SFT 데이터는 "MS MARCO, NQ, HotpotQA, NLI, Dureader, T²-Ranking, SimCLUE, MIRACL, MLDR, Mr.TyDi, Multi-CPR, CodeSearchNet **.etc**"(labeled 약 7M)에 "high-quality synthetic data"(약 12M)를 더한 것이다.
- 합성 데이터의 문서는 "Qwen3 base model의 pre-training corpus"에서 모았다(부록 A.1). 이 corpus는 공개 목록이 없다.

판단:
- 이름이 적힌 데이터셋 중 Amazon 데이터는 없다. 그러나 목록이 "etc."로 끝나고, Table 6 기준 SFT 단계 학습 쌍의 약 60%(12M / 19M)는 출처를 확인할 수 없는 문서에서 만든 것이다. 12-11 답변이 말한 "충분한 근거를 찾지 못한" 경우에 해당한다. 같은 보고서를 쓰는 Qwen3-Embedding에 대한 질문이 바로 이 상황이었다.
- Qwen3-Reranker는 Qwen3 causal LM이 chat template으로 "yes"/"no" 다음 token 확률을 내는 구조다. 우리는 텍스트를 생성하지 않고 logit만 썼지만, "local 생성형 LLM 금지"에 걸린다고 볼 여지도 있다.
- 그래서 최종 제출에서 Q1을 뺀다. 나머지 모델의 근거는 그대로 충분하다.
  - `bert-base-uncased`, `bert-large-uncased`: fine-tuning 없음. Pre-training은 BookCorpus와 English Wikipedia.
  - `msmarco-bert-base-dot-v5`: model card에 MS MARCO passage ranking으로 학습했다고 적혀 있다.
- Q1을 쓴 실험(노트 33의 zero-shot pilot, 38–43)은 기록으로 남긴다. 보고서에는 결과와 함께 최종 제출에서 뺀 이유를 적는다.

## 두 후보 (validation, 2-fold)
Q1이 빠지면 101–230위를 채점하는 cross-encoder가 없다. 그래서 230개 목록을 유지할지가 하나 남는다. 두 가지를 val로 쟀다.

| Stack | 후보 | V1 R@10 | V2\* R@10 | 평균 R@10 | Gate 정확도 (held-out) |
|---|---|---|---|---|---|
| H1 (노트 43, Q1 포함) | 230 | 0.7775 | 0.8625 | 0.8200 | 0.743–0.759 |
| N1 (Q1 없음, R2는 `R2_r2r`) | 100 | 0.7255 | 0.8150 | 0.7702 | 0.712–0.737 |
| **N2 (Q1 없음)** | 230 | 0.7230 | 0.8235 | **0.7732** | 0.713–0.726 |
| N2의 gate 없는 단일 stack (참고) | 230 | 0.7320 | 0.8145 | 0.7732 | – |

- **N2를 최종으로 정했다.** #43에서 Q1 하나만 뺀 구조라서 바꾼 것이 가장 적다. Val도 N1보다 0.003 높다. 두 결과를 본 뒤에 정했고, 다른 변형은 시험하지 않았다.
- **Q1의 몫은 val 0.047이다.** 노트 38에서 Q1을 더했을 때의 이득(+0.0335)보다 크다. 이후의 230개 목록(노트 39, 40)과 regime gate(노트 41)가 Q1 점수에 기대어 이득을 냈기 때문이다. Q1 없이는 101–230위 후보의 근거가 약하다.
- V2\*(정답이 train 상품)는 230개 목록에서 0.0085 올랐다. 101–230위의 train 상품은 R2가 채점하기 때문이다. V1은 0.0025 내렸다.
- Gate의 cross-encoder 입력(M5의 "리뷰 있음 − 없음" 최댓값) 가중치는 0이 됐다. Q1의 같은 입력은 H1에서 +1.09였다. M5는 top-100만 보므로 이 입력이 약하다.

## 제출 전 기대
| | 중심 / 범위 | 근거 |
|---|---|---|
| #44 N2 + T1 | **0.824 / 0.81 – 0.83** | Q1을 처음 더했을 때(노트 38) val 이득의 0.79배가 Kaggle로 옮겨 갔다. Val 손실 0.047 × 0.79 ≈ 0.037을 #43에서 뺀다. Val + 0.04–0.05라는 지금까지의 차이로도 0.81–0.82다 |
| #44b N2만 (T1 없음) | 0.815 | T1의 몫은 #43과 비슷하게 0.008–0.010 |
| #44c gate 없는 단일 stack + T1 (`N2s_test_route_ltr_csls_sinkhorn.csv`) | #44 ± 0.003 | Val 평균이 같다(0.7732). Gate는 V2\*에서 +0.009, V1에서 −0.009. Test는 양쪽 리뷰가 5개씩이라 V2\*보다 train 리뷰 근거가 강하므로, gate 쪽이 조금 유리하다고 본다 |

**최종 선택 규칙 (Kaggle을 보기 전에 기록):** 최종 제출은 #44로 둔다. #44c가 #44보다 public에서 0.003 이상 높을 때만 #44c로 바꾼다. 0.003은 이 단계의 변경들이 보인 public 차이(0.002 이하)보다 큰 값이다. #44c는 보고서의 gate ablation이기도 하다.

## Test 진단 (제출 전)
| | #43 (H1 + T1) | **#44 (N2 + T1)** | #44b (N2만) |
|---|---|---|---|
| Gate 확률 평균 / 0.5 초과 비율 | 0.475 / 0.450 | 0.473 / 0.443 | 같음 |
| Top-1이 train 상품인 비율 | 0.558 | 0.567 | 0.609 |
| #43 대비 top-1 같음 / top-10 겹침 | – | 0.683 / 0.702 | – |

- Gate 평균은 #43과 거의 같다. 정답이 train 상품인 test query 비율의 추정치(0.51, 노트 03)와 같은 방향이다.
- #43 대비 top-1이 32% 바뀐다. Q1이 순위에 크게 기여했다는 뜻이다.

## 결과 (Kaggle)
| 제출 | Public R@10 | 제출 전 기대 | #43 / #43b 대비 |
|---|---|---|---|
| #44 N2 + T1 (`2022320102_final.csv`로 제출) | **0.83180** | 0.824 (0.81 – 0.83) | #43 대비 −0.0293 (val 손실 0.047의 0.62배). Qwen 없는 이전 최고 #37(0.81589)보다 +0.0159 |
| #44b N2만 | 미제출 | 0.815 | |
| #44c 단일 stack + T1 | 미제출 | #44 ± 0.003 | |

- 마감일(12-19)에 #44b와 #44c는 제출하지 않기로 했다. 선택 규칙에 따라 최종 제출은 #44(`2022320102_final.csv`, Kaggle 0.83180)로 둔다.
- 0.83180은 기대 범위(0.81–0.83)의 위쪽 끝을 조금 넘었다. Qwen 없는 이전 최고 #37(0.81589)보다 +0.0159다.

## 재현과 보고서
- `scripts/run.sh`의 최종 파일을 N2로 바꿨다. Full mode에서 Q1 학습 단계를 뺐다.
- `src/repro.py`의 검사 대상도 N2와 M4k100·M5k100·R2u230으로 바꿨다.
- 보고서의 방법, 결과표와 framework 그림을 N2 기준으로 고치고, Q1 실험은 "최종 제출에서 제외"로 표시한다.
