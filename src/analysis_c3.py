"""Diagnostics for the C3 result (aggregate counts only; no review text is printed).

1. Exact duplicate reviews between query reviews and train reviews.

Each review is normalized (markup cleaned, lowercased, non-alphanumerics collapsed to one space) and hashed. Reviews
shorter than a minimum normalized length are counted separately, since short generic reviews repeat by chance.
  train  how many train reviews also appear under a different train item (cross-item duplicates)
  val    val query reviews against train-split reviews. Val golds carry no train-split reviews, so every match here
         points to a different item: the false-match rate of an exact-duplicate signal.
  test   test query reviews against all train reviews: how often a test query shares a review with a train item, and
         whether the matched item is already ranked first / in the top 10 by the scored fusion submissions.
2. Length of review concatenations in words, as a proxy for truncation at 512 BERT word pieces (about 390 words at
   roughly 1.3 word pieces per word), for the test query, the train review document and the V2* query / gold document.
Writes results/C3_diagnostics.json.
Usage: python -m src.analysis_c3
"""
import hashlib
import json
import re
from collections import defaultdict

import numpy as np

from src.common import RESULTS_DIR, load_all, load_split, set_seed
from src.exp_a7 import V2_DOC_REVIEWS as V2_DOC, V2_QUERY_REVIEWS as V2_QUERY
from src.text import clean

MIN_LENS = (0, 30, 100)
TRUNC_WORDS = 390
NON_ALNUM = re.compile(r"[^a-z0-9]+")
COMPARE = ("C2_test_B3_a0.2_w0.3_t4", "C3_test_B3_cos_r0t0_d0.75t4", "C1_test_B3_alpha0.2")


def norm_hash(text: str):
    t = NON_ALNUM.sub(" ", clean(text).lower()).strip()
    return hashlib.md5(t.encode("utf-8")).hexdigest(), len(t)


def main():
    set_seed(42)
    catalog, train, test, _ = load_all()
    val_ids = load_split()
    index = {c["item_id"]: k for k, c in enumerate(catalog)}
    tr_item = [index[q["item_id"]] for q in train]
    is_val = [q["query_id"] in val_ids for q in train]

    owners = defaultdict(set)        # hash -> train items (all 20k)
    owners_split = defaultdict(set)  # hash -> train-split items only
    tr_h = []
    for q, item, v in zip(train, tr_item, is_val):
        hs = [norm_hash(r["text"]) for r in q["reviews"]]
        tr_h.append(hs)
        for h, _ in hs:
            owners[h].add(item)
            if not v:
                owners_split[h].add(item)

    out = {"min_lengths": list(MIN_LENS), "train": {}, "val": {}, "test": {}}
    for L in MIN_LENS:
        long_ = [(h, item) for hs, item in zip(tr_h, tr_item) for h, n in hs if n >= L]
        cross = sum(len(owners[h]) > 1 for h, _ in long_)
        out["train"][L] = {"reviews": len(long_), "cross_item_duplicates": cross, "rate": round(cross / max(1, len(long_)), 4)}

    def query_stats(queries, table, L):
        n_rev = n_match = 0
        per_query = []      # (matched review count, distinct matched items)
        for q in queries:
            items, k = set(), 0
            for r in q["reviews"]:
                h, n = norm_hash(r["text"])
                if n < L:
                    continue
                n_rev += 1
                if h in table:
                    n_match += 1
                    k += 1
                    items |= table[h]
            per_query.append((k, items))
        return n_rev, n_match, per_query

    val = [q for q in train if q["query_id"] in val_ids]
    for L in MIN_LENS:
        n_rev, n_match, pq = query_stats(val, owners_split, L)
        out["val"][L] = {"reviews": n_rev, "matched_reviews": n_match, "review_match_rate": round(n_match / max(1, n_rev), 4),
                         "queries_with_match": round(float(np.mean([k > 0 for k, _ in pq])), 4)}

    cands = {}
    for name in COMPARE:
        p = RESULTS_DIR / "cands" / f"{name}.npz"
        if p.exists():
            d = np.load(p)
            pos = {qq: i for i, qq in enumerate(d["query_ids"].tolist())}
            cands[name] = (pos, d["item_idx"][:, :10])
    for L in MIN_LENS:
        n_rev, n_match, pq = query_stats(test, owners, L)
        k = np.array([kk for kk, _ in pq])
        n_items = np.array([len(it) for _, it in pq])
        rec = {"reviews": n_rev, "matched_reviews": n_match, "review_match_rate": round(n_match / max(1, n_rev), 4),
               "queries_with_match": round(float(np.mean(k > 0)), 4),
               "matched_reviews_per_query": {str(j): int((k == j).sum()) for j in range(6)},
               "queries_with_single_matched_item": int(((k > 0) & (n_items == 1)).sum()),
               "queries_with_several_matched_items": int((n_items > 1).sum())}
        single = [(q["query_id"], next(iter(it))) for q, (kk, it) in zip(test, pq) if kk > 0 and len(it) == 1]
        for name, (pos, top) in cands.items():
            r1 = np.mean([top[pos[qid], 0] == item for qid, item in single]) if single else None
            r10 = np.mean([item in top[pos[qid]] for qid, item in single]) if single else None
            rec[f"single_match_item_rank1_in_{name}"] = None if r1 is None else round(float(r1), 4)
            rec[f"single_match_item_in_top10_of_{name}"] = None if r10 is None else round(float(r10), 4)
        out["test"][L] = rec
    words = lambda q, sel: sum(len(clean(q["reviews"][j]["text"]).split()) for j in sel)
    tr = [q for q in train if q["query_id"] not in val_ids]
    sets = {"test_query_5": [words(q, range(5)) for q in test], "train_review_doc_5": [words(q, range(5)) for q in tr],
            "v2s_query_reviews_0_2": [words(q, V2_QUERY) for q in val], "v2s_gold_doc_reviews_3_4": [words(q, V2_DOC) for q in val]}
    out["length_words"] = {k: {"p50": float(np.median(v)), "p90": float(np.percentile(v, 90)),
                               f"share_over_{TRUNC_WORDS}": round(float(np.mean(np.array(v) > TRUNC_WORDS)), 4)} for k, v in sets.items()}
    (RESULTS_DIR / "C3_diagnostics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"train": out["train"], "val": out["val"], "test_queries_with_match": {L: out["test"][L]["queries_with_match"] for L in MIN_LENS},
                      "length_words": out["length_words"]}, indent=1))


if __name__ == "__main__":
    main()
