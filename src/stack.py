"""Experiments M3/M4/M4k100: learning-to-rank stack of the first-stage score and a cross-encoder, then T1 on test.

Stage 1 (LTR): a conditional logit (listwise softmax with a linear scorer; the ListNet top-1 loss) over each query's
candidate list, with two features: the fused first-stage score s (z-scored per query over the whole catalog, so it has
the same scale on val and test) and the raw cross-encoder logit c. P(d | q) = softmax_d(w_s s + w_c c); (w_s, w_c)
are the maximum-likelihood estimate of the gold on the 2,000 val queries (C1 top-50, scored by the cross-encoder).
The weights also fix the score scale. The val estimate is reported with 2-fold cross-fitting (fit on one half,
evaluate on the other).
Stage 2 (T1): CSLS followed by capacity-constrained Sinkhorn (src.transductive) on the stacked score, with the pool =
all test queries and K = the test list depth; beta is fitted on the val stacked score cut to the same depth.

Test inputs: results/cands/<ce>_test.npz (cross-encoder logits for the top-K of the T1 submission) and the C2 fused
score of the same items (results/cands/C2_test_B3_a0.2_w0.3_t4.npz; the T1 list is a re-ordering of its top-100).
The train-review route inside C2 cannot be validated on val (val golds are train items), so its Kaggle-chosen weight
is kept and only the cross-encoder weight relative to the first-stage score is learned.
Usage: python -m src.stack                                (M3: cross-encoder M2_ce, top-30)
       python -m src.stack --ce M4_ce --tag M4            (M4: cross-encoder trained 3 epochs, top-50)
       python -m src.stack --ce M4k100_ce --tag M4k100    (M4 weights, lists scored down to rank 100)
"""
import argparse
import json
import time

import numpy as np
from scipy.optimize import minimize

from src.common import RESULTS_DIR, ROOT, SUBMISSION_DIR, TOP_K, load_all, save_result, set_seed, write_submission
from src.metrics import gold_ranks, summarize
from src.transductive import csls, fit_beta, method_scores, rerank, shared_top1, val_cands

VAL_FIRST = "C1_B3_alpha0.2"                          # val first-stage candidates (top-100, fused score)
TEST_FIRST = "C2_test_B3_a0.2_w0.3_t4"                 # test first-stage fused score (best fusion, with the review route)
T1_REF = "T1_test_C2_B3_a0.2_w0.3_t4_csls_sinkhorn"    # best submission before the cross-encoder, for the diagnostics
M3_REF = "M3_test_C2_ce_ltr_csls_sinkhorn"             # best submission with the 1-epoch cross-encoder, for the diagnostics
M4_REF = "M4_test_C2_ce_ltr_csls_sinkhorn"             # best submission with the 3-epoch cross-encoder (top-50), for the diagnostics


def nll(w, S, C, r):
    Z = w[0] * S + w[1] * C
    Z = Z - Z.max(1, keepdims=True)
    return -np.mean(Z[np.arange(len(r)), r] - np.log(np.exp(Z).sum(1)))


def fit_ltr(S, C, r) -> np.ndarray:
    """MLE of (w_s, w_c) over the queries whose gold is in the list."""
    m = r >= 0
    return minimize(nll, x0=[1.0, 0.5], args=(S[m], C[m], r[m]), method="L-BFGS-B").x


def cross_fit(S, C, r, seed: int = 42):
    """2-fold cross-fitted stacked scores (each half scored by weights fitted on the other half) and the fold weights."""
    perm = np.random.default_rng(seed).permutation(len(r))
    half = np.zeros(len(r), bool)
    half[perm[: len(r) // 2]] = True
    cross, fold_w = np.zeros_like(S), []
    for tr in (half, ~half):
        wf = fit_ltr(S[tr], C[tr], r[tr])
        cross[~tr] = wf[0] * S[~tr] + wf[1] * C[~tr]
        fold_w.append([round(float(x), 4) for x in wf])
    return cross, fold_w


def cut(idx, score, k):
    o = np.argsort(-score, 1, kind="stable")[:, :k]
    return np.take_along_axis(idx, o, 1), np.take_along_axis(score, o, 1)


def validate(ce: str):
    vi, vs, vg = val_cands(VAL_FIRST)
    d = np.load(RESULTS_DIR / "cands" / f"{ce}_val.npz")
    C = d["ce"].astype(np.float64)
    L = C.shape[1]
    I, S = vi[:, :L], vs[:, :L]
    assert (d["item_idx"] == I).all(), "cross-encoder val list differs from the first-stage top-L"
    r = gold_ranks(I, vg)
    w = fit_ltr(S, C, r)
    cross, fold_w = cross_fit(S, C, r)
    ks = (1, 10, 30)
    val = {"candidates": f"{VAL_FIRST} top-{L}", "n_queries": int(len(vg)),
           "first_stage": summarize(gold_ranks(rerank(I, S), vg), ks), "cross_encoder": summarize(gold_ranks(rerank(I, C), vg), ks),
           "ltr_2fold": summarize(gold_ranks(rerank(I, cross), vg), ks)}
    # where the gains come from: share of each first-stage gold-rank bucket that ends in the top-10
    after = {name: gold_ranks(rerank(I, sc), vg) for name, sc in (("first_stage", S), ("cross_encoder", C), ("ltr_2fold", cross))}
    val["top10_by_first_stage_rank"] = {
        f"{lo + 1}-{hi}": {"n": int(((r >= lo) & (r < hi)).sum()),
                           **{name: round(float(np.mean((a[(r >= lo) & (r < hi)] >= 0) & (a[(r >= lo) & (r < hi)] < 10))), 4)
                              for name, a in after.items()}}
        for lo, hi in ((0, 1), (1, 10), (10, 20), (20, min(L, 50))) + (((50, L),) if L > 50 else ())}
    stacked = w[0] * S + w[1] * C
    return w, fold_w, val, I, stacked, vg


def main():
    set_seed(42)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ce", default="M2_ce", help="cross-encoder experiment: results/cands/<ce>_{val,test}.npz")
    ap.add_argument("--tag", default="M3", help="submission prefix: <tag>_test_C2_ce_{ltr,ltr_csls_sinkhorn}")
    args = ap.parse_args()
    t0 = time.time()
    w, fold_w, val, vI, vstack, vg = validate(args.ce)
    dce = np.load(RESULTS_DIR / "cands" / f"{args.ce}_test.npz")
    qids, idx, C = dce["query_ids"].tolist(), dce["item_idx"].astype(np.int64), dce["ce"].astype(np.float64)
    K = idx.shape[1]
    vI_k, vS_k = cut(vI, vstack, K)
    beta, beta_csls = fit_beta(vS_k, vI_k, vg), fit_beta(csls(vI_k, vS_k), vI_k, vg)
    vms = method_scores(vI_k, vS_k, beta, beta_csls)
    val[f"ltr_top{K}_t1_pool2000"] = summarize(gold_ranks(rerank(vI_k, vms["csls_sinkhorn"]), vg), (1, 10, 30))
    val["ltr_in_sample"] = summarize(gold_ranks(rerank(vI_k, vS_k), vg), (1, 10, 30))
    print("[val]", json.dumps(val))

    # first-stage score of every test candidate (the T1 list re-orders the first stage's top-100)
    dfs = np.load(RESULTS_DIR / "cands" / f"{TEST_FIRST}.npz")
    assert dfs["query_ids"].tolist() == qids
    fi, fs = dfs["item_idx"].astype(np.int64), dfs["scores"].astype(np.float64)
    o = np.argsort(fi, 1)
    fi_sorted, fs_sorted = np.take_along_axis(fi, o, 1), np.take_along_axis(fs, o, 1)
    pos = np.stack([np.searchsorted(a, b) for a, b in zip(fi_sorted, idx)])
    assert (np.take_along_axis(fi_sorted, pos, 1) == idx).all(), "a test candidate is missing from the first-stage top-100"
    S = np.take_along_axis(fs_sorted, pos, 1)
    stacked = w[0] * S + w[1] * C
    scores = {"ltr": stacked, "ltr_csls_sinkhorn": method_scores(idx, stacked, beta, beta_csls)["csls_sinkhorn"]}

    catalog, _, test_q, _ = load_all()
    ids = [c["item_id"] for c in catalog]
    qpos = {q: i for i, q in enumerate(qids)}
    item_of = {c["item_id"]: k for k, c in enumerate(catalog)}

    def top10_of(name):
        rows = (SUBMISSION_DIR / f"{name}.csv").read_text().splitlines()[1:]
        out = np.zeros((len(qids), TOP_K), np.int64)
        for line in rows:
            f = line.split(",")
            out[qpos[f[0]]] = [item_of[x] for x in f[1:]]
        return out

    names = {m: f"{args.tag}_test_C2_ce_{m}" for m in scores}
    refs = {"T1": T1_REF, "CE": args.ce, "M3": M3_REF, "M4": M4_REF}
    refs = {k: top10_of(v) for k, v in refs.items() if (SUBMISSION_DIR / f"{v}.csv").exists() and v not in names.values()}
    config = {"val_first_stage": VAL_FIRST, "val_cross_encoder": f"{args.ce}_val", "test_first_stage": TEST_FIRST,
              "test_cross_encoder": f"{args.ce}_test", "test_candidates": f"{T1_REF} top-{K}",
              "w_first_stage": round(float(w[0]), 4), "w_cross_encoder": round(float(w[1]), 4),
              "w_folds": fold_w, "fit": "conditional logit (listwise softmax, linear), MLE of the gold on val",
              "beta": round(beta, 4), "beta_csls": round(beta_csls, 4), "K": int(K), "pool": "all test queries"}
    for m, sc in scores.items():
        new = rerank(idx, sc)
        name = names[m]
        preds = {q["query_id"]: [ids[j] for j in new[qpos[q["query_id"]], :TOP_K]] for q in test_q}
        path = SUBMISSION_DIR / f"{name}.csv"
        write_submission(preds, test_q, set(ids), path)
        diag = {"shared_top1": shared_top1(new), "distinct_top1": len(set(new[:, 0].tolist()))}
        for ref, R in refs.items():
            diag[f"top1_same_as_{ref}"] = round(float(np.mean(new[:, 0] == R[:, 0])), 4)
            diag[f"top10_overlap_with_{ref}"] = round(float(np.mean([len(set(a) & set(b)) for a, b in zip(new[:, :TOP_K], R)]) / TOP_K), 4)
        prev = RESULTS_DIR / f"{name}.json"  # a re-run keeps a Kaggle score already recorded for the same file
        kaggle = json.loads(prev.read_text())["metrics"].get("kaggle_public_recall@10") if prev.exists() else None
        save_result(name, {**config, "method": m}, {"val": val, "kaggle_public_recall@10": kaggle},
                    submission=str(path.relative_to(ROOT)), diagnostics=diag, runtime_sec=round(time.time() - t0, 1))
        print(f"[{name}] {json.dumps(diag)}")
    print("w =", config["w_first_stage"], config["w_cross_encoder"], "folds", fold_w, "beta", config["beta"], config["beta_csls"])


if __name__ == "__main__":
    main()
