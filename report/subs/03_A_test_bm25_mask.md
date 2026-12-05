# 03 — `A_test_bm25_mask.csv` (train-item masking A/B) — 기각된 가설

| | |
|---|---|
| 생성 | 2026-12-05, `bash scripts/exp_a.sh` (stage A6), #02와 같은 score에서 생성 |
| Validation run | `results/A6_best_mask.json` (train-split 상품 18k개 masking) |
| Val R@10 (masked) | 0.5610 |
| Kaggle public R@10 | **0.27515** (unmasked 0.48675) |

## 무엇을 했나
Model은 #02와 같다. 다만 top 10을 고르기 전에 train 상품 20,000개를 candidate에서 모두 뺐다.

## 왜
EDA에서 나온 가설 H1을 검증하기 위해서다. Train 상품 20,000개는 모두 서로 다르고, catalog의 30,000개는 train에
한 번도 나오지 않는다. 이 30,000개는 test 19,858개를 모두 담을 만큼 많다. 만약 test 상품이 이 30,000개에서만
나왔다면, test top-10에 든 train 상품은 전부 확정 오답이다. 그러면 train 상품을 빼는 것만으로 candidate가 40%
줄어든다.

## 방법 (요약)
Train 상품 집합을 $T$라 할 때, 각 query $q$의 candidate는 $C=\{1..N\}\setminus T$이고
$\hat{y}(q)=\text{top10}_{d\in C}\, s(q,d)$다.

이는 $d\in T$에 대해 prior $P(d \text{가 test 정답}) = 0$을 두는 것과 같다. 같은 score 위에서 masked와 unmasked를
비교하므로, 이 A/B는 이 변수 하나만 분리해서 본다.

## 제출 전 기대
H1이 맞으면 validation과 비슷한 이득(+0.08, 0.482 → 0.561), test가 train과 겹치면 하락. 제출 전에도 진단 수치가
하나 있었다. Unmasked 제출 #02에서 top-1 예측의 39.2%가 train 상품이었다.

## 결과
Kaggle 점수가 0.48675에서 0.27515로 떨어졌다. **H1은 기각된다.** test 정답 중 상당수가 train 상품이다.

검증할 수 없는 대략적 추정도 해 봤다. 정답이 train 상품이든 아니든 찾는 난이도가 같고, masking이 나머지 query를
validation과 같은 비율(×1.16)로 돕는다고 가정하면, test 정답의 약 절반이 train 상품이다. 정답이 catalog 전체에서
균등하게 뽑혔다면 이 비율은 40%(20k/50k)가 된다.

## 교훈
- Train 상품을 masking하지 않는다. Masked validation 수치는 유효한 proxy가 아니다 (`figures/val_vs_kaggle.png`).
- 실패가 기회를 열었다. test 정답 중 다수가 train review 5개를 더 갖고 있으므로, review-to-review matching이 가능하다 (노트 04).
- 방법론 교훈: 개수 비교(30k ≥ 19,858)로 세운 가설은 증거가 아니다. A/B는 싸고 결정적이었다.

재현: `python -m src.lexical --split test --k1 3.0 --b 1.0 --query-mode binary --mask-train --exp-id A_test_bm25_mask`
