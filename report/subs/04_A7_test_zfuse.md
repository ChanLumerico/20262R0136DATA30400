# 04 / 05 — `A7_test_zfuse_w1_t5.csv`, `A7_test_zfuse_w0.5_t5.csv` (train review를 상품 근거로 사용)

| | |
|---|---|
| 생성 | 2026-12-05, `python -m src.exp_a7` |
| Base | #02 (BM25 k1=3.0, b=1.0, binary query weight) |
| Validation | `results/A7_summary.json`, `results/A7_V{1,2}_*.json` |
| Val R@10 (V1, V2 평균) | w=1, τ=5: 0.4587 · w=0.5, τ=5: 0.4575 · expansion 없음: 0.4427 |
| Kaggle public R@10 | **w=1: 0.56410** · w=0.5: 0.54043 (#02: 0.48675) |

## 무엇을 했나
Train 상품은 모두 review 5개를 갖고 있다. 이 review를 그 상품의 추가 근거로 쓴다. 그러면 test query를 catalog
텍스트뿐 아니라 같은 상품의 다른 review와도 비교할 수 있다.

## 왜
노트 03에서 test 정답 중 상당수가 train 상품임을 확인했다. 같은 상품의 review끼리는 catalog 텍스트에 없는 어휘를
공유한다. 사용법, 불만, 일상적인 상품 이름 같은 것들이다. 그래서 이런 query에서는 review-to-review matching이
review-to-catalog matching보다 쉬울 것으로 봤다.

## Validation 설계
Validation 상품의 review는 곧 그 query이므로, test 상황을 그대로 재현할 수 없다. 대신 두 scenario로 양쪽을 잰다.

- **V1, 정답 상품에 train review 없음**: query는 val review 5개 전부. Train-split 상품 18k개만 expansion한다. 정답이 train 상품이 아닌 test query에서 생기는 손실을 잰다.
- **V2, 정답 상품에 train review 있음**: query는 val review 0–2번. Val 상품은 review 3–4번으로, train-split 상품은 5개 전부로 expansion한다. 이득을 재지만 과소평가한다. 실제 test에서는 query도 review 5개, train 상품도 review 5개이기 때문이다.

Variant 선택에는 V1과 V2의 평균을 쓴다. test 정답의 대략 절반이 train 상품이라는 가정이다 (노트 03).

## 방법 (요약)
$s_m$은 catalog BM25 score, $s_r$은 그 상품의 train review를 이어 붙인 문서에 대한 BM25 score다.
$s_r$은 train 상품 20k개에만 있다.

| Variant | Score |
|---|---|
| concat | (catalog 텍스트 + review)를 한 문서로 본 BM25 |
| sum (w) | $s_m + w\,s_r$ |
| **z-fusion (w, τ)** | $z_m + w\cdot\max(0,\ z_r-\tau)$. $z$는 query별 표준화 점수이고, $z_r$은 expansion된 상품끼리만 계산 |

단순 variant가 실패한 원인은 분명하다. Review끼리는 "great", "love", "quality" 같은 일반 어휘를 공유한다.
그래서 expansion된 상품 전부의 점수가 오르고, train 상품 2만 개가 train에 없는 정답을 밀어낸다. V1에서
sum w=2는 R@10이 0.0055로 무너졌다.

z-fusion은 어떤 상품의 review 유사도가 그 query 안에서 이상치일 때만 review 근거를 더한다. 기준은 expansion된
상품 평균보다 $\tau$ 표준편차 위다. 즉 "이 상품의 review가 유난히 잘 맞는다"에 대한 단측 검정이다.

## 결과 (validation)
Figure: `figures/a7_tradeoff.png`.

| Variant | V1 R@10 | V2 R@10 | 평균 |
|---|---|---|---|
| none | 0.4820 | 0.4035 | 0.4427 |
| concat | 0.2940 | 0.4830 | 0.3885 |
| sum w=0.5 / 1 / 2 | 0.2100 / 0.0615 / 0.0055 | 0.5380 / 0.5360 / 0.5000 | 0.374 / 0.299 / 0.253 |
| z-fusion w=0.5, τ=5 | 0.4610 | 0.4540 | 0.4575 |
| **z-fusion w=1, τ=5** | 0.4385 | 0.4790 | **0.4587** |
| z-fusion w=1, τ=2 | 0.2450 | 0.5215 | 0.3832 |

(w, τ) 16개 조합 전체는 `results/A7_summary.json`에 있다. τ=5는 grid 경계값이다.

## 제출 전 기대
절반씩이라는 가정이 맞으면 #02(0.487)보다 약간 오를 것이다. V2가 test 이득을 과소평가하므로 더 오를 수도 있다.
두 제출은 w만 다르다. w=1이 w=0.5보다 높게 나오면 test에서 정답이 train 상품인 query가 우세하다는 뜻이다.
그러면 review를 더 적극적으로 쓰는 쪽이 이득이다.

## 결과 (Kaggle)
- w=1, τ=5: **0.56410**. #02 대비 +0.077이고, 지금까지의 best다.
- w=0.5, τ=5: 0.54043.
- 두 결과 모두 validation 추정(0.459)보다 0.08–0.11 높다 (`figures/val_vs_kaggle.png`의 삼각형). 원인 후보는 둘이다. (a) V2가 이득을 과소평가했다 (query 3개 대 문서 2개, test는 5개 대 5개). (b) test에서 정답이 train 상품인 query 비중이 50%보다 크다. 둘을 분리할 수는 없었다.
- w=1이 w=0.5보다 0.024 높았으므로, test에서는 review 근거를 더 적극적으로 쓰는 쪽이 이득이다.

## 추가 분석: 정답이 train 상품인 비중 $q$의 추정 — 결론 없음
`python -m src.analysis_a7` → `results/A7_mixture.json`.

방법: query마다 $z_{\max}=\max_{d\in T} z_r(q,d)$를 구한다. V1은 귀무분포(정답이 expansion되지 않음)이고, V2는
약한 양성분포다. $P(\cdot)$를 $z_{\max}>t$인 query의 비율이라 하면,
$P_{test} = q\,P_{pos} + (1-q)\,P_{V1}$이다. 여기서 $q \ge P_{test}-P_{V1}$이고, $P_{pos}\ge P_{V2}$라면
$q \le (P_{test}-P_{V1})/(P_{V2}-P_{V1})$이다.

| t | $P_{V1}$ | $P_{V2}$ | $P_{test}$ | $q$ 범위 | V2에서 argmax가 정답인 비율 |
|---|---|---|---|---|---|
| 8 | 0.318 | 0.431 | 0.453 | [0.135, 1.0] | 0.204 |
| 10 | 0.066 | 0.132 | 0.139 | [0.073, 1.0] | 0.300 |
| 12 | 0.020 | 0.043 | 0.037 | [0.018, 0.775] | 0.282 |

범위가 너무 넓어 쓸 수 없다. Lexical $z_{\max}$는 귀무분포와 양성분포를 거의 구분하지 못한다
(중앙값 V1 7.26, V2 7.73, test 7.79). V2에서 review 점수 1위 상품이 실제 정답인 비율도 14–43%에 그친다.
즉 lexical review 신호는 약하다. Dense encoder로 같은 분석을 다시 하면 분포가 분리될 수 있다.

## 교훈
- 정답에 review가 있는 V2에서도 lexical review matching은 약 0.54가 한계다. 일반 review 어휘가 BM25를 막는다.
- 그런데도 Kaggle에서 +0.077을 얻었다. test에서는 review-to-review 경로의 가치가 validation 추정보다 크다.
- Validation이 이 경로를 과소평가하므로, 이 경로의 hyperparameter (w, τ)를 validation만으로 고르면 너무 보수적이 된다. 다음 단계에서 고칠 평가 설계의 과제다.
- 다음은 dense (semantic) encoder다. Catalog 경로와 review-to-review 경로 모두를 강화할 것으로 기대한다.

재현: `python -m src.exp_a7`
