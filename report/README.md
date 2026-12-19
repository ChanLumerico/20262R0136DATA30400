# Submission log & experiment notes

Kaggle submission 하나마다 노트 하나를 둔다. 노트에는 무엇을 시도했는지, 왜 했는지, 이론 요약, 제출 전 기대,
결과, 교훈을 적는다. 모든 수치는 `results/*.json`에서 가져왔고, figure는 같은 파일로부터
`python -m src.report_figures`로 생성한다.

과제: 한 상품의 review 5개가 주어지면 50,000개 catalog에서 후보 10개를 순위대로 반환한다. 지표는 Recall@10.
Local validation: train query 2,000개를 상품 단위로 떼어 냈고, category 기준으로 stratify했다 (`results/split_val.json`).

## Submissions

| # | 파일 (`submissions/`) | 방법 | Val R@10 | Kaggle public R@10 | 노트 |
|---|---|---|---|---|---|
| 01 | `A_test_tfidf_nomask.csv` | TF-IDF cosine, catalog 전체 field | 0.3475 | **0.34736** | [01](subs/01_A_test_tfidf_nomask.md) |
| 02 | `A_test_bm25_nomask.csv` | BM25 (k1=3.0, b=1.0), 전체 field, binary query weight | 0.4820 | **0.48675** | [02](subs/02_A_test_bm25_nomask.md) |
| 03 | `A_test_bm25_mask.csv` | #02에서 train 상품 20k개를 candidate에서 제외 | 0.5610* | **0.27515** | [03](subs/03_A_test_bm25_mask.md) |
| 04 | `A7_test_zfuse_w1_t5.csv` | #02 + train review를 상품 근거로 쓰는 calibrated z-fusion (w=1, τ=5) | 0.4587† | **0.56410** | [04](subs/04_A7_test_zfuse.md) |
| 05 | `A7_test_zfuse_w0.5_t5.csv` | #04와 같고 w=0.5 (더 보수적) | 0.4575† | **0.54043** | [04](subs/04_A7_test_zfuse.md) |
| 06 | `B1_zs_bert_base.csv` | zero-shot dense, `bert-base-uncased` (MLM만), mean pooling, cosine | 0.0285 | 미제출 (val 0.03) | [06](subs/06_B_zeroshot_dense.md) |
| 07 | `B2_zs_msmarco_bert_dot.csv` | zero-shot dense, `msmarco-bert-base-dot-v5` (MS MARCO bi-encoder), dot | 0.3760 | **0.40034** | [06](subs/06_B_zeroshot_dense.md) |
| 08 | `B3_ft_msmarco_listwise.csv` | B2를 fine-tuning, list-wise in-batch negatives, 3 epochs | **0.5805** | **0.60932** | [08](subs/08_B3_ft_msmarco_listwise.md) |
| 09 | `C1_test_B3_alpha0.2.csv` | fusion: $z_{dense} + 0.2\,z_{BM25}$ | **0.6405** | **0.65011** | [09](subs/09_C_fusion.md) |
| 10 | `C2_test_B3_a0.2_w0.1_t5.csv` | #09 + train-review route (w=0.1, τ=5) | 0.6438‡ | **0.67247** | [09](subs/09_C_fusion.md) |
| 11 | `C2_test_B3_a0.2_w0.2_t5.csv` | #09 + train-review route (w=0.2, τ=5) | 0.6420‡ | **0.68456** | [09](subs/09_C_fusion.md) |
| 12 | `C2_test_B3_a0.2_w0.2_t4.csv` | review route (w=0.2, τ=4), Kaggle–val fit 예측 0.702 | 0.6382‡ | **0.69191** | [09](subs/09_C_fusion.md) |
| 13 | `C2_test_B3_a0.2_w0.3_t4.csv` | review route (w=0.3, τ=4), fit 예측 0.698 | 0.6175‡ | **0.69392** | [09](subs/09_C_fusion.md) |
| 14 | `C2_test_B3_a0.2_w0.3_t3.csv` | review route (w=0.3, τ=3), fit 예측 0.723 (먼 외삽) | 0.5920‡ | **0.68657** | [09](subs/09_C_fusion.md) |
| 15 | `B3all_ft_msmarco_listwise.csv` | B3 설정으로 train 20k 전부 학습 (최종 dense 모델). Dense review route(DR) 후보도 함께 생성 | – (val 학습에 사용) | pending | [15](subs/15_B3all_dense_review.md) |
| 16 | `C3_test_B3_cos_r0t0_d0.75t4.csv` | C2 best에서 lexical review 경로를 dense review route로 대체 (w=0.75, τ=4), 사전 규칙의 primary | 0.6230‡ | **0.67912** | [16](subs/16_C3_dense_review_fusion.md) |
| 17 | `C3_test_B3_cos_r0t0_d0.5t4.csv` | #16과 같고 w=0.5 (첫 실행의 primary; V1이 0.029 높음) | 0.6365‡ | **0.67761** | [16](subs/16_C3_dense_review_fusion.md) |
| 18 | `C3_test_B3_cos_r0t0_d0.2t4.csv` | #16과 같고 w=0.2 (conservative) | 0.6410‡ | **0.66804** | [16](subs/16_C3_dense_review_fusion.md) |
| 19 | `C3_test_B3all_cos_r0t0_d0.75t4.csv` | #16의 dense와 DR을 B3all로 교체 | –§ | **0.67982** | [16](subs/16_C3_dense_review_fusion.md) |
| 20 | `C3_test_B3all_cos_r0t0_d0.5t4.csv` | #17의 dense와 DR을 B3all로 교체 | –§ | 미제출 | [16](subs/16_C3_dense_review_fusion.md) |
| 21 | `T1_test_C2_B3_a0.2_w0.3_t4_csls_sinkhorn.csv` | #13의 top-100을 test query 전체와 함께 다시 정렬: CSLS(hub 보정) → capacity Sinkhorn(상품 하나는 최대 한 query의 정답). 기대 약 0.72 | +0.0075¶ | **0.72665** | [21](subs/21_T1_transductive.md) |
| 22 | `T1_test_C2_B3_a0.2_w0.3_t4_csls.csv` | #21에서 CSLS만 (capacity 제약의 기여를 보는 ablation). 기대 약 0.717 | +0.0075¶ | **0.72252** | [21](subs/21_T1_transductive.md) |
| 23 | `M2_ce.csv` | Cross-encoder(`bert-base-uncased`, listwise LCE, hard negative 7개)로 #21의 top-30만 다시 정렬 (단독 ablation). 기대 약 0.686 | 0.6585 | **0.71074** | [23](subs/23_M2_cross_encoder.md) |
| 24 | `M3_test_C2_ce_ltr_csls_sinkhorn.csv` | #13의 1단계 점수 + cross-encoder를 val에서 학습한 conditional logit으로 결합, 그 위에 T1 (main). 기대 약 0.754 | 0.6885 / 0.696♯ | **0.75375** | [24](subs/24_M3_ltr_stack.md) |
| 25 | `M3_test_C2_ce_ltr.csv` | #24에서 T1을 뺀 stack만 (cross-encoder 위 T1의 기여를 보는 ablation). 기대 약 0.725 | 0.6885♯ | **0.74740** | [24](subs/24_M3_ltr_stack.md) |
| 26 | `M4_test_C2_ce_ltr_csls_sinkhorn.csv` | #24와 같은 pipeline에서 cross-encoder를 3 epoch 학습(epoch는 실행 전에 고정한 규칙으로 선택)하고 test 후보를 top-50으로 늘림 (main). 기대 약 0.773 | 0.704 / 0.707♯ | **0.77389** | [26](subs/26_M4_three_epochs.md) |
| 27 | `M4_test_C2_ce_ltr.csv` | #26에서 T1을 뺀 stack만 (ablation). 기대 약 0.770 | 0.704♯ | **0.76634** | [26](subs/26_M4_three_epochs.md) |
| 28 | `M4_ce.csv` | M4 cross-encoder 점수만으로 #21의 top-50을 정렬 (ablation, #23과 비교). 기대 약 0.728 | 0.681 | **0.73250** | [26](subs/26_M4_three_epochs.md) |
| 29 | `M4k100_test_C2_ce_ltr_csls_sinkhorn.csv` | #26과 같은 M4 weights로 후보 51–100위를 더 채점해 stack과 T1이 후보 100개를 봄 (main, 학습 없음). 기대 약 0.777 | 0.706 / 0.7145♯ | **0.77681** | [29](subs/29_M4k100_depth100.md) |
| 30 | `M4k100_test_C2_ce_ltr.csv` | #29에서 T1을 뺀 stack만 (ablation). 기대 약 0.768 | 0.706♯ | **0.76674** | [29](subs/29_M4k100_depth100.md) |
| 31 | `M5_test_C2_ce_ltr_csls_sinkhorn.csv` | #29의 stack에 bert-large cross-encoder(M5, 2 epoch)의 점수를 세 번째 feature로 더하고 그 위에 T1 (main). Test 채점은 실행 전에 정한 val 기준(+0.005)을 넘어서 진행. 기대 약 0.784 | 0.719 / 0.7165♯ | **0.78648** | [31](subs/31_M5_bert_large.md) |
| 32 | `M5_test_C2_ce_ltr.csv` | #31에서 T1을 뺀 stack만 (ablation). 기대 약 0.779 | 0.719♯ | **0.77691** | [31](subs/31_M5_bert_large.md) |
| 35 | `R1_test_route_ltr_csls_sinkhorn.csv` | #31의 후보와 cross-encoder는 그대로 두고, stack에 train review 경로(학습한 구간 선형 항)와 **리뷰 시각**·평점 차이 feature를 더함. 학습은 정답에 리뷰가 없는/있는 val scenario를 반씩 섞어서, 그 위에 T1 (main). 기대 약 0.820 | 0.7592※ | **0.81256** | [35](subs/35_R1_route_stack.md) |
| 36 | `R1_test_route_ltr.csv` | #35에서 T1을 뺀 stack만 (ablation). 기대 약 0.810 | 0.7592※ | **0.80209** | [35](subs/35_R1_route_stack.md) |
| 37 | `R3_test_route_ltr_csls_sinkhorn.csv` | #35에 리뷰끼리 비교하는 cross-encoder(R2, msmarco-bert-base를 같은 상품 리뷰 쌍으로 학습)의 점수 두 개를 stack feature로 더함, 그 위에 T1. 기대 약 0.816 | 0.7648※ | **0.81589** | [37](subs/37_R3_r2r_feature.md) |
| 37b | `R3_test_route_ltr.csv` | #37에서 T1을 뺀 stack만 (ablation) | 0.7648※ | **0.80330** | [37](subs/37_R3_r2r_feature.md) |
| 38 | `R4_test_route_ltr_csls_sinkhorn.csv` | #37의 stack에 fine-tune한 Qwen3-Reranker-0.6B(Q1)를 네 번째 cross-encoder로 더함(test top-100 전부 채점), 그 위에 T1. 기대 약 0.842 | 0.7983※ | **0.84248** ◇ | [38](subs/38_R4_qwen_route_stack.md) |
| 38b | `R4_test_route_ltr.csv` | #38에서 T1을 뺀 stack만 (ablation). 기대 약 0.831 | 0.7983※ | **0.83492** ◇ | [38](subs/38_R4_qwen_route_stack.md) |
| 39 | `D1_test_route_ltr_csls_sinkhorn.csv` | #38의 후보 목록을 100개에서 200개로 늘림(101–200위는 Q1과 R2만 채점, M4·M5 점수 없음을 feature로 표시), 그 위에 T1. 실행 전에 정한 val 기준(+0.005)을 넘어 채택. 기대 #38 + 0.0045 | 0.8043※ | **0.85003** ◇ | [39](subs/39_D_depth200.md) |
| 39b | `D1_test_route_ltr.csv` | #39에서 T1을 뺀 stack만 (ablation). 기대 #38b + 0.0045 | 0.8043※ | **0.84187** ◇ | [39](subs/39_D_depth200.md) |
| 40 | `U1_test_route_ltr_csls_sinkhorn.csv` | #39의 200개 목록에 1단계에서 빠진 dense(B3) top-100 후보 30개를 더함(Q1, R2로 채점), 그 위에 T1. 실행 전에 정한 val 기준(D 대비 +0.005)을 넘어 채택. 기대 약 0.858 | 0.8120※ | **0.85406** ◇ | [40](subs/40_U_dense_union.md) |
| 40b | `U1_test_route_ltr.csv` | #40에서 T1을 뺀 stack만 (ablation). 기대 약 0.850 | 0.8120※ | **0.84399** ◇ | [40](subs/40_U_dense_union.md) |
| 41 | `G1_test_route_ltr_csls_sinkhorn.csv` | #40의 하나의 stack을 둘로 나눔: 정답이 train 상품일 때(리뷰 있는 후보만)와 아닐 때(리뷰 없는 후보만)의 stack을, query마다 "정답이 train 상품일 확률"을 추정하는 gate로 섞음. 그 위에 T1. 기대 #40 + 0.006 | 0.8187※ | **0.86050** ◇ | [41](subs/41_G_regime_gate.md) |
| 41b | `G1_test_route_ltr.csv` | #41에서 T1을 뺀 stack만 (ablation). 기대 #40b + 0.006 | 0.8187※ | **0.85114** ◇ | [41](subs/41_G_regime_gate.md) |
| 43 | `H1_test_route_ltr_csls_sinkhorn.csv` | #41의 gate가 R2 점수의 바닥 높이(query 리뷰 수를 따라감)를 지름길로 배우지 않도록, R2 점수에서 query별 중앙값을 뺌. Expert 순위는 그대로, gate 입력만 바뀜. 그 위에 T1. 기대 #41 + 0.002 | 0.8200※ | **0.86111** ◇ | [43](subs/43_H_r2r_centered.md) |
| 43b | `H1_test_route_ltr.csv` | #43에서 T1을 뺀 stack만 (ablation). 기대 #41b + 0.002 | 0.8200※ | **0.85295** ◇ | [43](subs/43_H_r2r_centered.md) |
| 44 | `N2_test_route_ltr_csls_sinkhorn.csv` | **최종 제출** (`2022320102_final.csv`와 같은 파일). 규칙 검토 결과 Qwen3-Reranker(Q1)는 학습 데이터 목록이 "etc."로 끝나 확인할 수 없으므로 뺌. #43에서 Q1만 빼고 같은 230개 후보, regime gate, R2 centering, T1. 기대 0.824 | 0.7732※ | **0.83180** | [44](subs/44_N_no_qwen.md) |
| 44b | `N2_test_route_ltr.csv` | #44에서 T1을 뺀 stack만 (ablation). 기대 0.815 | 0.7732※ | 미제출 | [44](subs/44_N_no_qwen.md) |
| 44c | `N2s_test_route_ltr_csls_sinkhorn.csv` | #44에서 regime gate를 빼고 단일 stack + T1 (gate ablation). 기대 #44 ± 0.003 | 0.7732※ | 미제출 | [44](subs/44_N_no_qwen.md) |

\* Masked validation. "test 상품은 train과 겹치지 않는다"는 가정 위의 수치인데, Kaggle 결과로 이 가정이 기각됐다. 따라서 유효한 proxy가 아니다.
† 두 validation scenario(정답 상품에 train review가 없음 / 있음)의 평균. validation으로는 test 상황을 정확히 재현할 수 없다. 노트 04 참조.
‡ V1과 V2\*의 평균. V2\*는 dense와 BM25에는 review 5개를, review 경로에만 review 0–2번을 쓴다. 노트 09 참조.
¶ C1 val(2,000 query)에서의 변화량. Test 규모(19,858 query)의 효과는 val로 잴 수 없어서 BM25 testbed(train query 20,000개)로 쟀다. 노트 21 참조.
♯ Stack 가중치를 val의 한쪽 절반으로 학습하고 다른 절반에서 잰 값(2-fold). 1단계는 C1이다(review route는 val에서 검증할 수 없음). "/" 뒤의 값(0.696, 0.707, 0.7145, 0.7165)은 val pool 2,000에서 T1까지 적용한 값. 노트 24, 26, 29, 31 참조.
※ V1(정답에 train review 없음)과 V2\*(정답에 리뷰 3–4번이 있음, 쿼리 쪽 리뷰 feature는 0–2번만)의 2-fold R@10 평균(0.7225 / 0.7960). 같은 기준에서 #31 stack은 0.7193이다. 노트 35 참조.
◇ Qwen3-Reranker-0.6B(Q1)를 쓴 제출. 이 모델은 학습 데이터 목록이 "etc."로 끝나 과제 규칙(Amazon 상품 데이터로 fine-tuning되지 않았음을 문서로 확인)을 충족한다고 확인할 수 없어서, 최종 제출 후보에서 뺐다. 노트 44 참조.
§ B3all은 val 상품을 학습에 썼으므로 validation이 불가능하다. Hyperparameter는 B3로 검증한 값을 그대로 쓴다.

제출 없는 실험: [32a](subs/32a_M6_item_view.md) M6(상품 텍스트를 더 보는 bert-large; val gate는 통과했지만 test 채점 중 AWS 예산 소진), [33](subs/33_Q1_qwen_reranker.md)의 zero-shot Qwen3-Reranker / Qwen3-Embedding pilot(둘 다 stack 이득 없음; 같은 노트의 fine-tune한 Q1은 #38부터 쓰임), [42](subs/42_Q1R_review_docs.md) Q1R(fine-tune한 Q1이 train 리뷰를 문서로 읽음; val 0.8197로 실행 전 기준 0.8217 미달, test 채점 안 함).

## Figures

| Figure | 내용 |
|---|---|
| ![](figures/a_runs.png) | 실험 A의 모든 validation run (실패한 run 포함) |
| ![](figures/a4_grid.png) | BM25 k1 × b grid와 한 단계 확장 |
| ![](figures/recall_curve.png) | TF-IDF, default BM25, best BM25의 Recall@k (k = 1…1000) |
| ![](figures/val_vs_kaggle.png) | Local validation 대 Kaggle public score |
| ![](figures/a7_tradeoff.png) | A7 trade-off: 정답 상품에 train review가 있으면 이득, 없으면 손해 |
| ![](figures/b3_training.png) | B3 fine-tuning의 epoch별 validation recall (zero-shot, BM25 기준선 포함) |
| ![](figures/c_fusion.png) | C1 BM25 가중치 α 곡선과 RRF, C2 review 경로의 비용(V1)과 이득(V2\*) |
| ![](figures/c_kaggle_fit.png) | Review 경로의 세기(V2\* − V1)에 따른 Kaggle 점수. 제출 전에 적어 둔 직선 fit 예측(속이 빈 점)과 실제 값 |
| ![](figures/t1_transductive.png) | T1: pool(함께 보는 query 수)이 커질수록 transductive re-ranking의 이득이 커진다(BM25 testbed). 오른쪽은 top-1 공유율 대비 고친 오류 비율과 test의 위치 |
| ![](figures/c3_fusion.png) | C3: lexical review 경로(C2 grid), lexical + dense review route, dense review route로 대체한 경우의 V1(비용) 대 V2\*(이득) |
| ![](figures/m3_reranker.png) | M2/M3: val에서 1단계, cross-encoder 단독, LTR stack의 recall과, 1단계 정답 순위별로 re-ranking 후 top-10에 든 비율 |
| ![](figures/m4_training.png) | M4: cross-encoder의 epoch별 train loss와 val R@10(단독, 2-fold stack). 속이 빈 점은 M2(1-epoch schedule). Epoch는 실행 전에 고정한 규칙으로 선택 |
| ![](figures/framework.png) | 최종 pipeline(#44)의 framework: 1단계 후보 생성(B3 dense, BM25, train-review route의 z-score fusion) → T1 → 230개 후보 → cross-encoder 2개(bert-base M4, bert-large M5, top-100)와 train-review feature(query별 중앙값을 뺀 R2, dense review route, 리뷰 시각·평점 차이) → regime gate로 섞는 두 expert의 learning-to-rank stack → T1. 각 학습 요소에 쓴 데이터 표시 |
| ![](figures/kaggle_progress.png) | 최종 pipeline의 단계별 best 제출의 Kaggle public Recall@10과 직전 단계 대비 이득 (pipeline 순서). Q1을 쓴 제출(#38–#43)은 뺐다 |

## 현재까지의 결론

1. Kaggle에서 BM25가 TF-IDF보다 0.14 높다 (0.347 → 0.487). 이득의 대부분은 (k1, b) tuning과 binary query term weight에서 나왔다.
2. Masking하지 않은 local validation은 Kaggle과 0.005 이내로 맞는다. 따라서 model selection에 쓸 수 있다.
3. test 정답 상품은 train 상품과 크게 겹친다. train 상품을 masking하자 Kaggle 점수가 0.487에서 0.275로 떨어졌다.
4. Train review를 상품 근거로 쓰자 Kaggle이 0.487에서 0.564로 올랐다 (+0.077). 단, review 근거가 query 안에서 이상치일 때만 더하는 calibrated fusion으로 써야 한다. 단순 expansion은 validation에서 무너졌다.
5. A7의 validation 추정(0.459)은 Kaggle(0.564)을 크게 과소평가했다. 정답이 train 상품인 경우를 validation으로 충실히 재현하지 못하는 것이 현재 가장 큰 평가상의 공백이다.
6. Lexical 방법은 0.56 수준이고 leaderboard 상위권은 0.8 이상이다. 다음 수단은 semantic (dense) retrieval이며, catalog 경로와 train-review 경로 모두에 적용한다.
7. Zero-shot dense는 BM25보다 낮다 (MS MARCO bi-encoder val 0.376 vs 0.482). Domain과 query 길이가 다르기 때문이다. 하지만 fine-tuning 3 epochs로 val 0.5805가 되어 BM25를 +0.099 넘었다.
8. BM25와 fine-tuned dense는 서로 다른 query를 맞힌다 (val oracle R@10 0.6805). 다음은 fusion(실험 C)이다.
9. Dense 모델은 Kaggle이 val보다 0.024–0.029 높았다 (B2, B3). 학습하지 않은 B2도 같은 폭이므로, B3의 차이는 train 상품을 외운 효과라기보다 dense 모델 공통의 val–test 차이로 보인다. "fine-tuning이 train 상품을 기억해 크게 이득을 볼 것"이라던 기대는 지지되지 않았다.
10. z-score fusion $z_d + 0.2\,z_b$로 val R@10이 0.6405가 되었다 (B3 대비 +0.060, RRF 0.6025보다 높음). Dense와 함께 쓰면 lexical review 경로의 validation 이득은 작아진다.
11. 그러나 Kaggle에서는 review 경로를 더할수록 좋았다 (0.650 → 0.672 → 0.685). Kaggle − V1 = a + q(V2\* − V1)로 맞추면 q = 1.17 > 1이다. 즉 V2\*도 test의 review 경로 이득을 과소평가한다. 이 경로는 validation만으로는 고를 수 없고, Kaggle을 보조 신호로 쓴다 (public overfitting 위험을 감수).
12. Review 경로의 Kaggle 이득은 포화한다. 직선 fit이 0.723을 예측한 가장 공격적인 설정(w=0.3, τ=3)은 0.687이었고, 최선은 w=0.3, τ=4의 0.694다. Validation은 방향을 알려 주지만 최적 세기는 알려 주지 못한다. 이 축에 public 제출을 6개 썼으므로, 이후 선택에서는 제출 수를 아낀다.
13. Dense review route(DR, train 상품의 review 묶음을 B3로 인코딩해 query와 비교)로 lexical review 경로를 대체하면 validation에서는 base를 넘었지만, Kaggle에서는 0.668–0.680으로 base(0.694)보다 낮았다(**실패**). Validation에서 같은 위치의 lexical 설정보다 Kaggle이 0.014 낮다. Exact duplicate review는 없었다(가설 기각). 대신 test에서는 review 묶음의 1/3이 512 token을 넘어 잘리지만, V2\*에서는 5–15%만 잘린다. 그래서 V2\*가 dense 방법을 test보다 유리하게 잰다(간접 증거).
14. **Test query 전체를 함께 보는 transductive re-ranking(T1)으로 0.694 → 0.727 (+0.033, best).**
    - 진단: test에서는 query의 56%가 다른 query와 같은 상품을 1위로 뽑았다(val 7.5%). 정답 상품은 서로 다르므로 이 충돌은 대부분 오답이다.
    - 방법: CSLS(hub 보정) → capacity Sinkhorn(상품 하나는 최대 한 query의 정답).
    - 검증: test와 규모가 같은 BM25 testbed(train query 20,000개)에서 효과를 확인했다. 제출 전 예측 범위 0.715–0.730 안에 들어왔다.
    - Capacity 제약만의 기여는 +0.004였다. 이는 test 정답이 서로 다르다는 전제를 지지한다.
15. **Cross-encoder re-ranker와 learning-to-rank stack, 그 위에 T1로 0.727 → 0.754 (+0.027, best).**
    - Cross-encoder(`bert-base-uncased`, listwise LCE, hard negative): 단독으로 val 0.6405 → 0.6585, Kaggle 0.711(C2 best 0.694보다 높음).
    - 1단계 점수와의 stack(conditional logit, 가중치 2개를 val에서 MLE로 학습): val 0.6885, Kaggle 0.747. 두 점수는 서로 다른 오류를 내므로 결합이 단독보다 낫다.
    - Stack 위에서 T1을 다시 적용하자 +0.006을 더해 0.754가 됐다. T1이 C2 위에서 낸 +0.033보다 훨씬 작다. BM25 testbed의 같은 조건(+0.041)과 비교하면, 후보 수가 아니라 cross-encoder가 T1과 같은 오류(hub 상품)를 이미 고쳤기 때문이다.
    - Cross-encoder 계열은 test에서 val보다 강하게 작동했다(val 이득의 약 1.3–1.6배). 방법별 이득은 더해지지 않으므로, 결합의 효과는 결합해서 재야 한다.

16. **Cross-encoder를 3 epoch 학습하고 test 후보를 top-50으로 늘려 0.754 → 0.774 (+0.020, best).**
    - Epoch마다 val을 쟀고, 쓸 epoch는 실행 전에 고정한 규칙(2-fold stack의 val R@10 최대)으로 골랐다. Val은 epoch 2에서 거의 멈췄다(단독 0.681, 0.681).
    - 세 제출(stack + T1, stack, 단독) 모두 제출 전 기대 범위 안에 들어왔다.
    - Cross-encoder 단독의 이득은 test에서 val의 1.25배로 옮겨 갔다. 하지만 stack의 이득은 0.82배로 줄었다. Test의 1단계에 있는 route와 겹친 것으로 보인다(추정).
    - Val pool에서는 T1의 몫이 사라졌지만(+0.002), test에서는 +0.0076이 남았다. Val에서는 hub 보정(CSLS)의 몫만 보이고, test 규모의 capacity 제약의 몫은 보이지 않는다. T1의 효과는 test의 충돌률(top-1 공유율)로 판단해야 한다.
17. **같은 cross-encoder로 후보 51–100위까지 채점해 0.774 → 0.777 (+0.003, best). 학습 없이 GPU 1시간.**
    - Val 상한은 0.843 → 0.898로 올랐지만, stack의 R@10은 +0.002에 그쳤다. 51–100위 정답은 19%만 top-10으로 올라온다.
    - Test에서도 stack만으로는 +0.0004였다. 이득은 T1에서 나왔다(T1의 몫 +0.0076 → +0.0101). 후보 목록이 길수록 T1이 더 많이 고친다.
    - 이 시점의 최종 제출은 #29였다.
18. **Bert-large cross-encoder(M5)를 stack에 더해 0.777 → 0.786 (+0.0097, best). GPU 10.6시간.**
    - 남은 val 오류를 나누면 순서 쪽(정답이 top-100 안에 있지만 top-10 밖, 18.4%p)이 후보 쪽(10.2%p)보다 컸다. 그래서 같은 학습 방식에서 re-ranker만 키웠다(110M → 335M).
    - Test 채점(6시간) 전에 val gate를 실행 전에 정해 두었다(stack +0.005 이상). 결과는 +0.013으로 통과했다. Query 단위로 65개를 새로 맞히고 39개를 놓쳤다(sign test p ≈ 0.01).
    - Base와 large cross-encoder는 서로 보완한다. Large만 쓴 stack(0.7145)보다 둘을 함께 쓴 stack(0.719)이 높다.
    - Val pool에서는 T1이 처음으로 −0.0035였지만, test에서는 T1의 몫이 +0.0096으로 그대로 남았다. T1의 val 수치는 test 효과를 부호까지 틀리게 예측할 수 있다(결론 16과 같은 방향).
    - 이 시점의 최종 제출은 #31이었다.
19. **Train-review feature, R2, 230개 후보와 regime gate로 0.786 → 0.816(#37), 최종 #44(N2).** 자세한 내용은 노트 35–44.
    - Qwen3-Reranker-0.6B(Q1)를 더한 stack은 Kaggle 0.86111(#43)까지 올랐다. 그러나 TA 답변(학습 데이터가 문서로 확인되지 않으면 쓰지 않는다)에 비추어 보면, 이 모델은 SFT 데이터 목록이 "etc."로 끝나고 합성 데이터의 출처도 공개되지 않았다. 그래서 최종 제출에서 뺐다(노트 44).
    - 최종 제출은 #44다(`2022320102_final.csv`). `bash scripts/run.sh`가 이 파일을 byte 단위로 같게 다시 만든다(2026-12-17, clone과 같은 tree에서 확인).
