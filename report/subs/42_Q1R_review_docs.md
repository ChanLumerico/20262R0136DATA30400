# 42 — Q1R: fine-tune한 Q1이 상품 설명 대신 train 리뷰를 읽게 함 (gate와 expert A의 근거 강화)

| | |
|---|---|
| 상태 | 2026-12-15 11시 계획과 채택 규칙 기록(val 결과를 보기 전). 코드 `src/r2q.py`, `src/route_stack.py --features ...,q1r`. Mac Studio CPU smoke test 통과(weight check 차이 0.012). Mac Studio GPU 실행은 승인 대기 |
| Base | #41 (`G1_test_route_ltr_csls_sinkhorn.csv`, Kaggle 0.86050). 후보 목록, feature, gate 구조, T1은 그대로 |
| 바꾼 것 | 리뷰 있는 후보 중 query마다 G1 점수 상위 10개를, Q1 checkpoint가 "query 리뷰 대 그 후보의 train 리뷰"로 한 번 더 채점한다. 이 점수를 feature 3개와 gate 입력 1개로 더한다. 학습은 없다 |

## 왜 (진단, 2026-12-15, val과 집계 수치만)
- **#41의 이득은 val에서 test로 거의 그대로 옮겨 갔다**(전달 비율 0.96, 노트 41). 0.863까지 남은 거리는 0.0025다. Oracle regime(0.877)과의 차이를 보면, 남은 개선도 gate 정확도(0.74)에서 나와야 한다.
- **Gate는 query 리뷰 개수의 흔적으로 V1과 V2\*를 구분하지 않는다.** V1은 route feature를 query 리뷰 5개로, V2\*는 3개로 만든다. 그래서 gate가 이 차이를 지름길로 쓸 수 있다는 의심이 있었다. 같은 V1 query의 route, 시각, 평점 feature를 리뷰 3개로 다시 만들어 보았다. r2r과 dr는 시나리오별로 저장돼 있어서 이 확인에서는 뺐다. Gate 확률 평균은 0.321(5개)과 0.319(3개)로 같았다.
- **R2는 gate에 거의 기여하지 않는다.** r2r과 dr를 빼도 gate의 held-out 정확도는 0.73–0.75로 그대로다(같은 확인). R2 혼자서는 V2\* 정답을 리뷰 있는 후보 상위 10개에 62%만 넣는다. G1 점수로는 91%다.
- **상품 metadata에는 "정답 상품" 신호가 없다.** Catalog의 필드는 title, store, features, description뿐이다. Train 정답 상품 20,000개와 나머지 30,000개의 길이 분포가 거의 같다. 그나마 description이 빈 비율이 0.42 대 0.38로 조금 다르다. Catalog 순서에 따른 train 정답 비율도 모든 구간에서 0.39–0.41이다. 그래서 상품 사전확률 방향은 쓰지 않는다.
- 따라서 gate가 쓸 근거 자체를 강하게 해야 한다. 그 근거는 "query 리뷰가 어떤 train 상품의 리뷰와 같은 상품을 말하는가"다. 지금 가진 모델 중 "리뷰 ↔ 상품" 판단이 가장 강한 것은 Q1(노트 33)이다. Q1이 읽는 문서를 상품 설명에서 그 상품의 train 리뷰로 바꾼다. Q1은 학습 중에 리뷰를 문서로 본 적이 없다. 그래서 효과를 장담할 수 없는 pilot이다.

## 방법 (실행 전에 고정)
| 항목 | 값과 이유 |
|---|---|
| 모델 | `checkpoints/Q1_ce/final`(노트 33의 fine-tune 결과). 새 학습과 다운로드는 없다 |
| 입력 | Q1의 prompt와 길이를 그대로 쓴다. 최대 768 token, query 쪽은 384 token 이하다. Document 자리에는 후보의 train 리뷰를 넣는다. 리뷰마다 앞부분을 남기는 balanced truncation을 query와 같은 방식으로 쓰고, 문서 쪽은 768 − prompt − 384 token 이하다 |
| 시나리오 | route stack과 같다. V1은 query 리뷰 5개 대 train 상품의 리뷰 5개다. V2\*는 query 리뷰 0–2 대 val 상품의 리뷰 3–4다(다른 train 상품은 5개). Test는 5개 대 5개다 |
| 채점 대상 | query마다 리뷰 있는 후보 중 G1 점수 상위 10개다. val은 2-fold 점수, test는 전체 val로 맞춘 점수를 쓴다. V2\* 정답의 91.1%가 여기에 든다(도달 가능한 94.3% 중). Val 4만 쌍, test 약 19.9만 쌍이다 |
| Feature | `q1r_scored`(채점했으면 1), `q1r`(logit, 채점 안 했으면 0), `q1r_gap`(query 안 최댓값과의 차이). Gate 입력에는 query 안 `q1r` 최댓값 하나를 더한다(6개). 나머지는 #41과 같다 |
| 점검 | 실행 전에 저장된 Q1 val 점수 32쌍을 다시 채점한다. 차이가 0.1을 넘으면 멈춘다 |

## 채택 규칙 (val 결과를 보기 전에 기록)
- Val 평균 R@10(V1과 V2\*, 2-fold)이 **0.8217 이상**(G1 0.8187 + 0.003)이면 test를 채점해 제출 파일을 만든다. 0.863까지 필요한 거리가 0.0025이고, gate 변경의 전달 비율이 0.96이었기 때문에 이 기준을 잡았다. 이전 노트들(+0.005)보다 낮은 기준이고, 그 이유를 여기 적는다.
- 미달이면 test 채점 없이 멈추고 결과만 기록한다. K(10), prompt, feature 구성을 바꾼 변형은 시험하지 않는다.
- Mac Studio 실행은 val에서 자동으로 멈추고, 판정 뒤에 test를 따로 시작한다.

## 비용 추정
- Mac Studio(M4 Max) MPS, float32. Mac Studio CPU smoke test에서는 초당 3–4쌍이었다.
- MPS 속도는 아직 재지 않았다. A40 Q1 채점(초당 96쌍)과 MPS/L4 비율(노트의 기록: 채점 약 3.9배 느림)로 초당 10–25쌍을 예상한다. 그러면 val은 약 0.5–1시간, test는 약 2.5–5시간이다.
- Val 단계의 실측 속도로 test 시간을 다시 적는다.

## 결과 (validation)
(실행 후 기록)
