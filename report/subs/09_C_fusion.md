# 09–14 — C1 / C2 score fusion (`C1_test_B3_alpha0.2.csv`, `C2_test_B3_a0.2_w*_t*.csv`)

| | |
|---|---|
| 생성 | 2026-12-05, 로컬 Mac CPU, `python -m src.fusion` (160초). AWS가 push한 `results/cands/B3_*`를 사용 |
| 구성 요소 | B3 fine-tuned dense (노트 08) · BM25 best (노트 02) · train-review route (노트 04) |
| C1 val R@10 / R@100 / R@1000 | **0.6405 / 0.8980 / 0.9715** (α=0.2) |
| C2 val (V1, V2\*) R@10 | w=0.1, τ=5: 0.6305 / 0.6570 (평균 0.6438) · w=0.2, τ=5: 0.6175 / 0.6665 (평균 0.6420) |
| Kaggle public R@10 | C1 **0.65011** · C2 w=0.1,τ=5 **0.67247** · C2 w=0.2,τ=5 **0.68456** (현재 best) · 추가 변형 3개 pending |

## 무엇을 했나
지금까지 만든 세 신호를 query별 z-score로 맞춘 뒤 선형 결합했다.

$$\text{score}(q,d) = z_d(q,d) + \alpha\, z_b(q,d) + w\cdot\max\big(0,\ z_r(q,d)-\tau\big)$$

- $z_d$: B3 dense score를 catalog 전체에 대해 표준화한 값. AWS에서 top-100만 저장했으므로, 그 밖의 상품에는 100위 점수(상한)를 준다. Dense top-100 밖에서는 나머지 항이 순위를 정하는 셈이다.
- $z_b$: BM25 score를 catalog 전체에 대해 표준화한 값.
- $z_r$: 상품의 train review 문서에 대한 BM25 score를 train 상품끼리만 표준화한 값(노트 04의 z-fusion 항).

## 왜
노트 08에서 BM25와 B3가 맞히는 query가 서로 달랐다(val R@10 oracle 0.6805, B3 단독 0.5805). Dense는 의미를 잡고,
BM25는 상품명·모델명 같은 정확한 문자열 일치를 잡는다(추정). Score를 표준화하면 scale이 다른 두 모델을 하나의 가중치로 결합할 수 있다.

## C1: dense + BM25 (validation으로 선택)
Figure: `figures/c_fusion.png` 왼쪽.

| α | 0 | 0.1 | **0.2** | 0.3 | 0.5 | 1.0 | RRF (k=60) |
|---|---|---|---|---|---|---|---|
| R@10 | 0.5810 | 0.6245 | **0.6405** | 0.6290 | 0.6035 | 0.5570 | 0.6025 |
| R@100 | 0.8980 | 0.9035 | 0.8980 | 0.8840 | 0.8685 | 0.8465 | 0.9060 |

- BM25를 약하게(α=0.2) 더하면 R@10이 +0.060 오른다. 너무 세게 더하면(α ≥ 0.75) dense 단독보다 나빠진다.
- RRF(순위만 사용)는 0.6025로 z-score 결합보다 낮다. 점수 크기에 담긴 확신 정도가 유용하다는 뜻이다.
- α=0이 B3 단독(0.5805)과 0.0005 다른 것은 AWS에서 점수를 float16으로 저장해 생긴 동점 처리 차이다(query 1개).

## C2: train-review route 추가
A7(노트 04)에서 validation이 review 경로의 이득을 과소평가했으므로, 이번에는 test에 더 가까운 V2\*를 만들었다.

- **V1**: val 정답에 train review가 없다. 정답이 train 상품이 아닌 test query에서 생기는 손실을 잰다.
- **V2\***: val 정답에 review 3–4번이 있다. Review 경로의 query는 review 0–2번만 쓰고, dense와 BM25는 review 5개를 모두 쓴다. Dense와 BM25는 catalog 텍스트와 비교하므로 누출이 없다. 그래서 review 경로만 test(5개 대 5개)보다 약하게 측정된다. 즉 V2\*는 review 경로에 대해 여전히 보수적이다.

결과(figure 오른쪽, 15개 조합 전체는 `results/C_B3_summary.json`):
- Dense가 들어가자 review 경로의 이득이 A7 때보다 작아졌다. w=0 대비 V2\*는 최대 +0.041, 평균 기준 최선은 +0.003이다.
- 반대로 비용은 커졌다. w=1, τ=5에서 V1이 −0.13이다. Dense z는 상위 후보 사이 간격이 좁아서(top-1 z 평균 5.5, 100위 3.7) 작은 보너스로도 순위가 뒤집히기 때문이다.
- V1과 V2\* 평균으로 상위 2개(w=0.1과 0.2, τ=5)를 test 제출로 만들었다.

## 제출 전 기대
- **C1**: val 0.6405. B3의 Kaggle–val 차이(+0.029)와 BM25의 차이(+0.005) 사이를 생각하면 Kaggle은 0.65–0.67 정도일 것이다.
- **C2**: A7에서는 Kaggle이 review 경로를 val보다 더 높게 평가했다. 그래서 C2 ≥ C1을 기대하지만 차이는 작을 것이다(±0.01).
- 세 제출의 순서가 방향을 알려 준다. w=0.2 > w=0.1 > C1이면 review 경로를 더 적극적으로 써야 하고, 반대면 dense가 이미 그 정보를 흡수한 것이다.

## 결과 (Kaggle)
| 제출 | V1 | V2\* | 평균 | Kaggle |
|---|---|---|---|---|
| C1 (w=0) | 0.6405 | 0.6405 | 0.6405 | 0.65011 |
| C2 w=0.1, τ=5 | 0.6305 | 0.6570 | 0.6438 | 0.67247 |
| C2 w=0.2, τ=5 | 0.6175 | 0.6665 | 0.6420 | **0.68456** |

- 순서가 validation 평균과 반대로 나왔다. Validation은 세 설정을 거의 같다고 봤지만, Kaggle에서는 review 경로를 더 쓸수록 좋았다(+0.022, +0.012).
- C1의 Kaggle–val 차이는 +0.010으로, B3(+0.029)와 BM25(+0.005) 사이다.

## 추가 분석: Kaggle과 validation의 관계
`python -m src.analysis_c` → `results/C_kaggle_fit.json`, figure `figures/c_kaggle_fit.png`.

모델은 $\text{Kaggle} - V1 = a + q\,(V2^* - V1)$이다. V2\*가 review 경로의 이득을 정확히 잰다면, $q$는 test에서
정답이 train 상품인 query의 비율이므로 $0\le q\le 1$이어야 한다.

최소제곱 결과는 $a = 0.010$, $q = 1.17$, 최대 잔차 0.0009이다. $q>1$이므로 V2\*조차 이득을 과소평가한다.
원인으로는 review 경로가 V2\*에서는 3개 대 2개, test에서는 5개 대 5개라는 차이가 가장 유력하다.
단, 점 3개에 모수 2개라 증거는 약하다.

이 fit으로 예측한 위치의 변형 3개를 추가로 만들었다(`python -m src.fusion --test-only --test-variants 0.2:4,0.3:4,0.3:3`).

| 추가 제출 | V2\*−V1 | fit 예측 Kaggle | 비고 |
|---|---|---|---|
| `C2_test_B3_a0.2_w0.2_t4.csv` | 0.0795 | 0.702 | 관측 범위(0–0.049) 바로 밖 |
| `C2_test_B3_a0.2_w0.3_t4.csv` | 0.105 | 0.698 | |
| `C2_test_B3_a0.2_w0.3_t3.csv` | 0.179 | 0.723 | 먼 외삽. 직선 모델이 맞는지 시험하는 제출 |

**제출 전 기대**: 0.69–0.70 근처에서 포화할 것으로 본다. 먼 외삽(w=0.3, τ=3)이 예측대로 0.72에 가면 직선 모델이 맞는 것이고,
그보다 낮으면 이득이 포화하는 지점을 찾은 것이다. Public leaderboard로 hyperparameter 2개를 고르는 셈이므로,
private 점수와 어긋날 위험(public overfitting)은 남는다.

## 한계
- $z_d$는 top-100 밖이 상한값으로 잘려 있어 R@1000이 dense 단독(0.994)보다 낮다(0.97). Reranking(실험 D)에는 top-100이면 충분하다.
- α는 validation 2,000개로 고른 값이다. α=0.1~0.3 구간이 모두 0.62 이상이므로 크게 민감하지는 않다.

재현: `python -m src.fusion` (입력: `results/cands/B3_ft_msmarco_listwise_{val,test}.npz`)
