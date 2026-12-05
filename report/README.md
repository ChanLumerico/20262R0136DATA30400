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

\* Masked validation. "test 상품은 train과 겹치지 않는다"는 가정 위의 수치인데, Kaggle 결과로 이 가정이 기각됐다. 따라서 유효한 proxy가 아니다.
† 두 validation scenario(정답 상품에 train review가 없음 / 있음)의 평균. validation으로는 test 상황을 정확히 재현할 수 없다. 노트 04 참조.

## Figures

| Figure | 내용 |
|---|---|
| ![](figures/a_runs.png) | 실험 A의 모든 validation run (실패한 run 포함) |
| ![](figures/a4_grid.png) | BM25 k1 × b grid와 한 단계 확장 |
| ![](figures/recall_curve.png) | TF-IDF, default BM25, best BM25의 Recall@k (k = 1…1000) |
| ![](figures/val_vs_kaggle.png) | Local validation 대 Kaggle public score |
| ![](figures/a7_tradeoff.png) | A7 trade-off: 정답 상품에 train review가 있으면 이득, 없으면 손해 |

## 현재까지의 결론

1. Kaggle에서 BM25가 TF-IDF보다 0.14 높다 (0.347 → 0.487). 이득의 대부분은 (k1, b) tuning과 binary query term weight에서 나왔다.
2. Masking하지 않은 local validation은 Kaggle과 0.005 이내로 맞는다. 따라서 model selection에 쓸 수 있다.
3. test 정답 상품은 train 상품과 크게 겹친다. train 상품을 masking하자 Kaggle 점수가 0.487에서 0.275로 떨어졌다.
4. Train review를 상품 근거로 쓰자 Kaggle이 0.487에서 0.564로 올랐다 (+0.077). 단, review 근거가 query 안에서 이상치일 때만 더하는 calibrated fusion으로 써야 한다. 단순 expansion은 validation에서 무너졌다.
5. A7의 validation 추정(0.459)은 Kaggle(0.564)을 크게 과소평가했다. 정답이 train 상품인 경우를 validation으로 충실히 재현하지 못하는 것이 현재 가장 큰 평가상의 공백이다.
6. Lexical 방법은 0.56 수준이고 leaderboard 상위권은 0.8 이상이다. 다음 수단은 semantic (dense) retrieval이며, catalog 경로와 train-review 경로 모두에 적용한다.
