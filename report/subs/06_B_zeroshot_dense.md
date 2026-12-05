# 06 / 07 — `B1_zs_bert_base.csv`, `B2_zs_msmarco_bert_dot.csv` (zero-shot dense retrieval)

| | |
|---|---|
| 생성 | 2026-12-05, AWS L4, `notebooks/aws_B_dense.ipynb` (`python -m src.dense --mode zeroshot`) |
| 환경 | Python 3.10.20, torch 2.10.0+cu128, transformers 5.20.2, bf16 autocast (`results/aws_env_B.json`) |
| B1 | `bert-base-uncased` (MLM만 학습), mean pooling, cosine · val R@10 / R@100 / R@1000 = 0.0285 / 0.1000 / 0.2915 · 196초 |
| B2 | `sentence-transformers/msmarco-bert-base-dot-v5` (MS MARCO 500K pairs), mean pooling, dot · val = **0.3760 / 0.7100 / 0.9195** · 202초 |
| Kaggle public R@10 | B1: 제출 안 함 · B2: **0.40034** (val +0.024) |

## 무엇을 했나
Query(review 5개를 " | "로 이어 붙여 512 token에서 자름)와 문서(title | store | features | description, 256 token)를
같은 encoder로 각각 vector로 만들고, 내적 또는 cosine 상위 10개를 반환했다. 학습은 하지 않았다.

## 왜
- 결과표의 필수 항목인 "dense retrieval" 점수를 얻는다.
- 어휘가 겹치지 않아도 의미가 가까운 표현을 잡을 수 있는지 본다. 예를 들어 review의 사용 맥락과 catalog의 상품 설명은 단어가 달라도 뜻이 통할 수 있다. BM25의 한계(노트 02)를 보완하는 수단이다.
- 두 모델을 대조한다. B1은 retrieval 학습이 전혀 없는 기준선이고, B2는 retrieval 학습은 됐지만 다른 domain(웹 검색)에서 된 경우다.

## 방법 (요약)
Bi-encoder: $s(q,d)=\langle f(q), f(d)\rangle$, $f$ = Transformer 마지막 층의 mean pooling. B1은 cosine을 쓴다(L2 정규화).
Catalog 5만 개를 한 번 인코딩해 두고, query마다 행렬곱 한 번과 top-k로 검색한다.

모델 선택 기준(규칙 4)은 학습 데이터가 모델 카드에 명시된 것이다.
- B1: BookCorpus + English Wikipedia
- B2: 카드에 "trained on 500K (query, answer) pairs from the MS MARCO dataset", base는 bert-base-uncased. MarginMSE teacher는 카드에 기재되지 않았다.

## 제출 전 기대
- B1은 val처럼 0.03 안팎. MLM 표현은 문장 유사도용으로 학습되지 않아 의미 공간이 정렬돼 있지 않다(anisotropy).
- B2는 val 0.376 근처, BM25(0.487)보다 낮을 것이다. 이유는 둘이다. 첫째, MS MARCO는 짧은 검색어 → passage 구조인데, 이 과제는 긴 review 묶음 → 상품 문서다. 둘째, 512 token 절단으로 review 일부가 잘린다.
- 두 모델 모두 train 상품을 보지 않았으므로, Kaggle이 val과 비슷할 것이다(노트 01, 02의 패턴).

## 결과
B2의 Kaggle은 0.40034로 val(0.376)보다 0.024 높았다. Lexical 방법(차이 0.000–0.005)과 달리 dense 모델은 test에서 약간 더 잘 맞는다.
B1은 val 0.03으로 의미가 없어 제출하지 않았다. Validation 기준으로는 B2가 BM25보다 R@10은 낮지만(0.376 vs 0.482) R@1000은 비슷하다(0.920 vs 0.956).
그러므로 B2는 fine-tuning의 출발점으로 쓴다(노트 08).

재현: `python -m src.dense --model bert-base-uncased --mode zeroshot --save-test --exp-id B1_zs_bert_base`,
`python -m src.dense --model sentence-transformers/msmarco-bert-base-dot-v5 --mode zeroshot --save-test --exp-id B2_zs_msmarco_bert_dot`
