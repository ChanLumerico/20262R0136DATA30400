"""Transductive one-to-one re-ranking (experiment T1).

Premise: every catalog item is the gold of at most one query within a split. This holds for train (20,000 queries,
20,000 distinct items), and the test split is assumed to be built the same way. Then an item that is the top
candidate of many queries can be right for at most one of them. With 19,858 test queries this matters: 56% of the
test queries share their top-1 item with another query under the best submission, against 7.5% of the 2,000 val
queries, because collisions grow with the number of queries.

Method: capacity-constrained Sinkhorn scaling on the top-K candidates of every query (entropic optimal transport,
Cuturi 2013; dual / inverted softmax are its one-step versions). P0(d|q) = softmax_d(beta * s(q, d)); then alternate
(i) scale down every item column whose total mass exceeds 1, (ii) renormalize every query row to 1. Each query is
re-ranked by P. beta is fitted by maximum likelihood of the gold under P0 on labeled queries: a calibration of the
score scale, not a search over Recall.
Baseline from the same line of work: CSLS (Conneau et al. 2018): s' = 2 s - r(d), with r(d) the mean of item d's
CSLS_K highest scores over the queries whose top-K contain d (padded with the mean K-th score).

Testbed: all 20,000 train queries scored with BM25 (A6 best; untrained, so nothing is memorized), with distinct golds
and the same query count as test. The gain is measured on random subsets of 2k, 5k, 10k and 20k queries to show how
it grows with the number of competing queries; val (2,000 queries, fused C1 scores) is reported too.
Main method for test: CSLS followed by capacity Sinkhorn (CSLS removes the scorer's hubness bias, the capacity
constraint then removes the remaining collisions); CSLS alone is written too as the ablation.
Test mode also saves the main method's re-ranked top-K list to results/cands/T1_test_*.npz (input of the M2 re-ranker).
Pool check (poolcheck): on the same testbed, the share of T1's gain already inside a T1-selected top-30 pool and what
T1 adds when applied again with K = 30 (the setting of the M3 submissions).
Usage: python -m src.transductive testbed
       python -m src.transductive poolcheck
       python -m src.transductive test [--cands C2_test_B3_a0.2_w0.3_t4] [--calib C1_B3_alpha0.2]
"""
import argparse
import json
import time
from collections import Counter

import numpy as np
from scipy.optimize import minimize_scalar

from src.common import N_CATALOG, RESULTS_DIR, ROOT, SUBMISSION_DIR, TOP_K, load_all, save_result, set_seed, write_submission
from src.exp_a7 import BASE
from src.lexical import LexicalRetriever, Workspace, topk
from src.metrics import gold_ranks, summarize

K = 100
CSLS_K = 10
SIZES = (250, 500, 1000, 2000, 5000, 10000, 20000)
VAL_SIZES = (250, 500, 1000, 2000)


def standardize(S: np.ndarray) -> np.ndarray:
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)


def row_softmax(S: np.ndarray, beta: float) -> np.ndarray:
    P = np.exp(beta * (S - S.max(1, keepdims=True)))
    return P / P.sum(1, keepdims=True)


def fit_beta(S: np.ndarray, idx: np.ndarray, gold: np.ndarray) -> float:
    """Maximum likelihood of the gold under the row softmax, over queries whose gold is in the top-K."""
    r = gold_ranks(idx, gold)
    m = r >= 0
    Sg, rg = S[m], r[m]

    def nll(log_beta):
        b = np.exp(log_beta)
        Z = b * (Sg - Sg.max(1, keepdims=True))
        return -np.mean(Z[np.arange(len(rg)), rg] - np.log(np.exp(Z).sum(1)))
    return float(np.exp(minimize_scalar(nll, bounds=(np.log(1e-3), np.log(1e2)), method="bounded").x))


def sinkhorn(idx: np.ndarray, S: np.ndarray, beta: float, iters: int = 100, tol: float = 1e-3):
    """Rows sum to 1; item columns are scaled until no item carries more than 1 unit of mass."""
    P = row_softmax(S, beta)
    flat = idx.ravel()
    for it in range(iters):
        col = np.bincount(flat, weights=P.ravel(), minlength=N_CATALOG)
        if col.max() <= 1 + tol:
            break
        P = P / np.maximum(col, 1.0)[idx]
        P /= P.sum(1, keepdims=True)
    return P, it


def csls(idx: np.ndarray, S: np.ndarray, k: int = CSLS_K) -> np.ndarray:
    """2 s(q, d) - r(d): r(d) = mean of item d's k highest scores over the pool, padded with the mean K-th score."""
    pad = float(S[:, -1].mean())
    d, s = idx.ravel(), S.ravel()
    o = np.lexsort((-s, d))
    d, s = d[o], s[o]
    start = np.r_[0, np.flatnonzero(np.diff(d)) + 1]
    rank = np.arange(len(d)) - np.repeat(start, np.diff(np.r_[start, len(d)]))
    keep = rank < k
    total = np.bincount(d[keep], weights=s[keep], minlength=N_CATALOG)
    count = np.bincount(d[keep], minlength=N_CATALOG)
    return 2 * S - ((total + pad * (k - count)) / k)[idx]


def rerank(idx: np.ndarray, score: np.ndarray) -> np.ndarray:
    order = np.argsort(-score, axis=1, kind="stable")
    return np.take_along_axis(idx, order, 1)


def shared_top1(idx: np.ndarray) -> float:
    c = Counter(idx[:, 0].tolist())
    return round(sum(v for v in c.values() if v > 1) / len(idx), 4)


METHODS = ("sinkhorn", "csls", "csls_sinkhorn")


def method_scores(idx, S, beta, beta_csls) -> dict:
    """Score of every candidate under each method (aligned with idx); the pool is the query set passed in."""
    C = csls(idx, S)
    return {"base": S, "sinkhorn": sinkhorn(idx, S, beta)[0], "csls": C, "csls_sinkhorn": sinkhorn(idx, C, beta_csls)[0]}


def rerankings(idx, S, beta, beta_csls) -> dict:
    """Re-ranked candidate lists of every method."""
    return {m: rerank(idx, v) for m, v in method_scores(idx, S, beta, beta_csls).items()}


def evaluate(idx, S, gold, beta, beta_csls) -> dict:
    out = {}
    for m, ranked in rerankings(idx, S, beta, beta_csls).items():
        out[m] = summarize(gold_ranks(ranked, gold), ks=(1, 10, 100))
        out[m]["shared_top1"] = shared_top1(ranked)
        out[m]["top1_changed"] = float(np.mean(ranked[:, 0] != idx[:, 0]))
        out[m]["top10_overlap"] = float(np.mean([len(set(a) & set(b)) for a, b in zip(ranked[:, :TOP_K], idx[:, :TOP_K])]) / TOP_K)
    return out


def size_curve(idx, S, gold, sizes, max_reps=8) -> dict:
    """Recall@10 gain over the base ranking vs pool size, averaged over disjoint random pools of each size."""
    beta, beta_csls = fit_beta(S, idx, gold), fit_beta(csls(idx, S), idx, gold)
    perm = np.random.default_rng(42).permutation(len(idx))
    curve = {}
    for size in sizes:
        reps = [evaluate(idx[sel], S[sel], gold[sel], beta, beta_csls)
                for sel in (np.sort(perm[r * size:(r + 1) * size]) for r in range(min(max_reps, len(idx) // size)))]
        row = {"reps": len(reps), "base_recall@10": round(float(np.mean([r["base"]["recall@10"] for r in reps])), 4),
               "base_shared_top1": round(float(np.mean([r["base"]["shared_top1"] for r in reps])), 4)}
        for m in METHODS:
            g = np.array([r[m]["recall@10"] - r["base"]["recall@10"] for r in reps])
            row[f"{m}_gain@10"] = round(float(g.mean()), 4)
            row[f"{m}_gain@10_sd"] = round(float(g.std()), 4)
            row[f"{m}_gain@1"] = round(float(np.mean([r[m]["recall@1"] - r["base"]["recall@1"] for r in reps])), 4)
            for key in ("shared_top1", "top1_changed", "top10_overlap"):
                row[f"{m}_{key}"] = round(float(np.mean([r[m][key] for r in reps])), 4)
        curve[size] = row
        print(f"  n={size:>6} x{len(reps)} base R@10 {row['base_recall@10']:.4f} shared {row['base_shared_top1']:.3f} | "
              + " ".join(f"{m} {row[f'{m}_gain@10']:+.4f}" for m in METHODS))
    return {"beta": round(beta, 4), "beta_csls": round(beta_csls, 4), "curve": curve}


def val_cands(name: str):
    """Fused val candidates (top-100) and the val gold indices in the same order."""
    catalog, train, _, _ = load_all()
    index = {c["item_id"]: k for k, c in enumerate(catalog)}
    gold_of = {q["query_id"]: index[q["item_id"]] for q in train}
    d = np.load(RESULTS_DIR / "cands" / f"{name}_val.npz")
    return d["item_idx"].astype(np.int64), d["scores"].astype(np.float64), np.array([gold_of[q] for q in d["query_ids"].tolist()])


def bm25_train_topk():
    """BM25 (A6 best, z-scored) top-K for all train queries, and their gold indices (distinct)."""
    t0 = time.time()
    ws = Workspace(train_reviews=True)
    bm25 = LexicalRetriever(ws.corpus, BASE)
    n = ws.R_train.shape[0] // 5
    idx = np.empty((n, K), np.int64)
    S = np.empty((n, K), np.float64)
    for s in range(0, n, 256):
        e = min(n, s + 256)
        i, v = topk(standardize(bm25.score_block(ws.R_train[s * 5:e * 5])), K)
        idx[s:e], S[s:e] = i, v
    print(f"[testbed] BM25 top-{K} for {n:,} train queries ({time.time() - t0:.0f}s)")
    return idx, S, ws.train_item_idx


def testbed():
    t0 = time.time()
    idx, S, gold = bm25_train_topk()
    print("[testbed] BM25 on train queries (golds distinct)")
    bm25_curve = size_curve(idx, S, gold, SIZES)
    C, base10 = csls(idx, S), bm25_curve["curve"][SIZES[-1]]["base_recall@10"]
    robust = {}
    for f in (0.5, 1.0, 2.0):
        r = summarize(gold_ranks(rerank(idx, sinkhorn(idx, C, bm25_curve["beta_csls"] * f)[0]), gold), ks=(10,))["recall@10"]
        robust[f"beta_x{f:g}"] = round(r - base10, 4)
    bm25_curve["csls_sinkhorn_gain@10_vs_beta_scale"] = robust
    print(f"  csls_sinkhorn gain at n={SIZES[-1]} vs beta scale: {robust}")
    print("[val] fused C1 on val queries")
    vi, vs, vg = val_cands("C1_B3_alpha0.2")
    val_curve = size_curve(vi, vs, vg, VAL_SIZES)
    save_result("T1_testbed", {"testbed": "BM25 (A6 best, z-scored) on all train queries; fused C1 on val", "K": K, "csls_k": CSLS_K,
                               "sizes": list(SIZES), "val_sizes": list(VAL_SIZES), "pools": "disjoint random subsets, up to 8 per size"},
                {"bm25_train": bm25_curve, "val_C1": val_curve}, runtime_sec=round(time.time() - t0, 1))


def poolcheck(depth: int = 30):
    """BM25 testbed at test scale: how much of T1's gain is already inside a T1-selected top-`depth` pool (the M3 test
    candidates), and how much T1 still adds when applied again with K = `depth`. Explains #24 - #25 (note 24)."""
    t0 = time.time()
    idx, S, gold = bm25_train_topk()

    def r10(I, sc):
        r = gold_ranks(rerank(I, sc), gold)
        return round(float(np.mean((r >= 0) & (r < TOP_K))), 4)

    def t1(I, sc):
        return method_scores(I, sc, fit_beta(sc, I, gold), fit_beta(csls(I, sc), I, gold))["csls_sinkhorn"]

    T = t1(idx, S)
    o = np.argsort(-T, 1, kind="stable")[:, :depth]
    pI, pS = np.take_along_axis(idx, o, 1), np.take_along_axis(S, o, 1)
    m = {"base_top100": r10(idx, S), "t1_k100": r10(idx, T), "t1_pool_base_order": r10(pI, pS),
         "t1_pool_then_t1_k_depth": r10(pI, t1(pI, pS)), "t1_k_depth_on_base_top_depth": r10(idx[:, :depth], t1(idx[:, :depth], S[:, :depth]))}
    m["share_of_t1_gain_in_pool"] = round((m["t1_pool_base_order"] - m["base_top100"]) / (m["t1_k100"] - m["base_top100"]), 4)
    m["t1_again_gain"] = round(m["t1_pool_then_t1_k_depth"] - m["t1_pool_base_order"], 4)
    print(f"[poolcheck] {json.dumps(m)}")
    save_result("T1_pool_check", {"testbed": "BM25 (A6 best, z-scored) on all 20,000 train queries", "depth": depth, "K": K, "csls_k": CSLS_K,
                                  "beta": "MLE on the testbed lists of each step"}, m, runtime_sec=round(time.time() - t0, 1))


TEST_METHODS = ("csls_sinkhorn", "csls")


def test(cands: str, calib: str):
    """Re-rank a test submission's top-100 with the pool = all test queries; beta is fitted on the val candidates."""
    t0 = time.time()
    vi, vs, vg = val_cands(calib)
    beta, beta_csls = fit_beta(vs, vi, vg), fit_beta(csls(vi, vs), vi, vg)
    d = np.load(RESULTS_DIR / "cands" / f"{cands}.npz")
    qids, idx, S = d["query_ids"].tolist(), d["item_idx"].astype(np.int64), d["scores"].astype(np.float64)
    scores = method_scores(idx, S, beta, beta_csls)
    catalog, _, test_q, _ = load_all()
    ids = [c["item_id"] for c in catalog]
    pos = {q: i for i, q in enumerate(qids)}
    for m in TEST_METHODS:
        order = np.argsort(-scores[m], axis=1, kind="stable")
        new = np.take_along_axis(idx, order, 1)
        name = f"T1_test_{cands.replace('_test', '')}_{m}"
        if m == TEST_METHODS[0]:  # the main method's re-ranked top-K list: candidates for a later re-ranker
            np.savez_compressed(RESULTS_DIR / "cands" / f"{name}.npz", query_ids=np.array(qids), item_idx=new.astype(np.int32),
                                scores=np.take_along_axis(scores[m], order, 1).astype(np.float16))
        preds = {q["query_id"]: [ids[j] for j in new[pos[q["query_id"]], :TOP_K]] for q in test_q}
        path = SUBMISSION_DIR / f"{name}.csv"
        write_submission(preds, test_q, set(ids), path)
        overlap = np.array([len(set(a[:TOP_K]) & set(b[:TOP_K])) for a, b in zip(idx, new)])
        diag = {"shared_top1_before": shared_top1(idx), "shared_top1_after": shared_top1(new),
                "distinct_top1_before": len(set(idx[:, 0].tolist())), "distinct_top1_after": len(set(new[:, 0].tolist())),
                "top1_changed": round(float(np.mean(idx[:, 0] != new[:, 0])), 4),
                "top10_overlap_mean": round(float(overlap.mean() / TOP_K), 4), "top10_set_changed": round(float(np.mean(overlap < TOP_K)), 4)}
        prev = RESULTS_DIR / f"{name}.json"  # a re-run keeps a Kaggle score already recorded for the same file
        kaggle = json.loads(prev.read_text())["metrics"].get("kaggle_public_recall@10") if prev.exists() else None
        save_result(name, {"base_submission": cands, "method": m, "pool": "all test queries (top-100 each)", "csls_k": CSLS_K,
                           "beta": round(beta, 4), "beta_csls": round(beta_csls, 4), "beta_calibrated_on": f"{calib}_val (MLE of the gold)",
                           "K": int(idx.shape[1])}, {"kaggle_public_recall@10": kaggle}, submission=str(path.relative_to(ROOT)),
                    diagnostics=diag, runtime_sec=round(time.time() - t0, 1))
        print(f"[{name}] {json.dumps(diag)}")


def main():
    set_seed(42)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("testbed", "test", "poolcheck"))
    ap.add_argument("--cands", default="C2_test_B3_a0.2_w0.3_t4")
    ap.add_argument("--calib", default="C1_B3_alpha0.2")
    args = ap.parse_args()
    if args.mode == "testbed":
        testbed()
    elif args.mode == "poolcheck":
        poolcheck()
    else:
        test(args.cands, args.calib)


if __name__ == "__main__":
    main()
