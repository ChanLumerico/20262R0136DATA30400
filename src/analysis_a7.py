"""A7 analysis: how often does a query's best train-review match stand out, and what share of test queries
likely have a train item as gold? Only aggregate statistics are written (no review text).

For each query, z_max = max over expanded items of the per-query standardized review-BM25 score.
  V1   (gold not expanded)  -> null distribution: a high z_max is never the gold
  V2   (gold expanded, 3 query reviews vs 2 doc reviews) -> a weak positive distribution
  test (5 query reviews; all 20k train items expanded with 5 reviews)
With P(.) = share of queries with z_max > t:
  P_test = q * P_pos + (1 - q) * P_V1, so  q >= P_test - P_V1, and if P_pos >= P_V2 (V2 is pessimistic)
  q <= (P_test - P_V1) / (P_V2 - P_V1).
Usage: python -m src.analysis_a7 [--limit N]
"""
import argparse
import json

import numpy as np
import scipy.sparse as sp

from src.common import RESULTS_DIR, SMOKE_DIR, set_seed
from src.exp_a7 import BASE, V2_DOC_REVIEWS, V2_QUERY_REVIEWS, item_review_docs, review_rows
from src.lexical import N_REVIEWS, LexicalRetriever, Workspace, _bm25_doc_weights

THRESHOLDS = (3, 4, 5, 6, 8, 10, 12, 15)


def max_review_z(ws, docs, R, n_rev, batch=256):
    meta = LexicalRetriever(ws.corpus, BASE)  # only for query weighting
    WT = sp.csr_matrix(_bm25_doc_weights(docs, BASE.k1, BASE.b).T, dtype=np.float32)
    exp_idx = np.where(np.diff(docs.indptr) > 0)[0]
    n = R.shape[0] // n_rev
    zmax, arg = np.empty(n), np.empty(n, int)
    for s in range(0, n, batch):
        e = min(n, s + batch)
        agg = sp.kron(sp.eye(e - s, format="csr"), np.ones((1, n_rev)), format="csr").astype(np.float32)
        Q = meta._weigh_queries((agg @ R[s * n_rev:e * n_rev]).tocsr())
        S = (Q @ WT).toarray()[:, exp_idx]
        z = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)
        zmax[s:e], arg[s:e] = z.max(1), exp_idx[z.argmax(1)]
    return zmax, arg


def main():
    set_seed(42)
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    ws = Workspace(limit=args.limit, train_reviews=True)
    val_pos = np.where(ws.train_is_val)[0][:args.limit]
    gold = ws.train_item_idx[val_pos]
    is_val, all5 = ws.train_is_val, tuple(range(N_REVIEWS))

    z1, _ = max_review_z(ws, item_review_docs(ws, lambda p: () if is_val[p] else all5),
                         ws.R_train[review_rows(val_pos, all5)], N_REVIEWS)
    z2, a2 = max_review_z(ws, item_review_docs(ws, lambda p: V2_DOC_REVIEWS if is_val[p] else all5),
                          ws.R_train[review_rows(val_pos, V2_QUERY_REVIEWS)], len(V2_QUERY_REVIEWS))
    zt, _ = max_review_z(ws, item_review_docs(ws, lambda p: all5), ws.R_test, N_REVIEWS)

    rows = []
    for t in THRESHOLDS:
        p1, p2, pt = float((z1 > t).mean()), float((z2 > t).mean()), float((zt > t).mean())
        hit2 = z2 > t
        rows.append({
            "t": t, "P_V1": round(p1, 4), "P_V2": round(p2, 4), "P_test": round(pt, 4),
            "V2_precision_argmax_is_gold": round(float((a2[hit2] == gold[hit2]).mean()), 4) if hit2.any() else None,
            "q_lower": round(max(pt - p1, 0.0), 4),
            "q_upper": round(min((pt - p1) / (p2 - p1), 1.0), 4) if p2 > p1 else None,
        })
    q = lambda a: {f"p{k}": round(float(np.percentile(a, k)), 2) for k in (10, 25, 50, 75, 90, 99)}
    out = {"zmax_quantiles": {"V1": q(z1), "V2": q(z2), "test": q(zt)}, "thresholds": rows, "limit": args.limit}
    path = (SMOKE_DIR if ws.smoke else RESULTS_DIR) / "A7_mixture.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
