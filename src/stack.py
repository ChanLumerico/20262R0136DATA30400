"""Experiments M3/M4/M4k100/M5: learning-to-rank stack of the first-stage score and cross-encoders, then T1 on test.

Stage 1 (LTR): a conditional logit (listwise softmax with a linear scorer; the ListNet top-1 loss) over each query's
candidate list, with two features: the fused first-stage score s (z-scored per query over the whole catalog, so it has
the same scale on val and test) and the raw cross-encoder logit c. P(d | q) = softmax_d(w_s s + w_c c); (w_s, w_c)
are the maximum-likelihood estimate of the gold on the 2,000 val queries (C1 top-50, scored by the cross-encoder).
The weights also fix the score scale. The val estimate is reported with 2-fold cross-fitting (fit on one half,
evaluate on the other). With several cross-encoders (--ce a,b) each logit gets its own weight: w_s s + w_a c_a + w_b c_b.
Stage 2 (T1): CSLS followed by capacity-constrained Sinkhorn (src.transductive) on the stacked score, with the pool =
all test queries and K = the test list depth; beta is fitted on the val stacked score cut to the same depth.

Test inputs: results/cands/<ce>_test.npz (cross-encoder logits for the top-K of the T1 submission) and the C2 fused
score of the same items (results/cands/C2_test_B3_a0.2_w0.3_t4.npz; the T1 list is a re-ordering of its top-100).
The train-review route inside C2 cannot be validated on val (val golds are train items), so its Kaggle-chosen weight
is kept and only the cross-encoder weight relative to the first-stage score is learned.
Usage: python -m src.stack                                (M3: cross-encoder M2_ce, top-30)
       python -m src.stack --ce M4_ce --tag M4            (M4: cross-encoder trained 3 epochs, top-50)
       python -m src.stack --ce M4k100_ce --tag M4k100    (M4 weights, lists scored down to rank 100)
       python -m src.stack --ce M4k100_ce,M5_ce --tag M5 --gate      (M5 gate on val, before the test pass; GATE_RULE)
       python -m src.stack --ce M4k100_ce,M5k100_ce --tag M5         (M5: bert-large cross-encoder added to the M4k100 stack)
       python -m src.stack --ce M4k100_ce,M5k100_ce,M6_ce --tag M6 --gate   (M6 gate)
       python -m src.stack --ce M4k100_ce,M5k100_ce,M6k100_ce --tag M6      (M6: bert-large with more item text, added to the M5 stack)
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
M4K100_REF = "M4k100_test_C2_ce_ltr_csls_sinkhorn"     # best submission with the M4 weights on the top-100, for the diagnostics
GATE_MIN = 0.005                                       # 10 of the 2,000 val queries
GATE_RULE = (f"the last cross-encoder of --ce is scored on test only if adding it to the stack raises the 2-fold val R@10 "
             f"(same folds) by at least {GATE_MIN}; fixed before the M5 run")


def combine(w, S, Cs):
    """w_s S + w_1 C_1 + w_2 C_2 + ... (Cs: a list of cross-encoder logit matrices; one matrix gives w_s S + w_c C)."""
    Z = w[0] * S
    for j, C in enumerate(Cs):
        Z = Z + w[j + 1] * C
    return Z


def as_list(C):
    return C if isinstance(C, list) else [C]


def nll(w, S, Cs, r):
    Z = combine(w, S, Cs)
    Z = Z - Z.max(1, keepdims=True)
    return -np.mean(Z[np.arange(len(r)), r] - np.log(np.exp(Z).sum(1)))


def fit_ltr(S, C, r) -> np.ndarray:
    """MLE of (w_s, w_c...) over the queries whose gold is in the list. C: one logit matrix or a list of them."""
    Cs, m = as_list(C), r >= 0
    return minimize(nll, x0=[1.0] + [0.5] * len(Cs), args=(S[m], [c[m] for c in Cs], r[m]), method="L-BFGS-B").x


def cross_fit(S, C, r, seed: int = 42):
    """2-fold cross-fitted stacked scores (each half scored by weights fitted on the other half) and the fold weights."""
    Cs = as_list(C)
    perm = np.random.default_rng(seed).permutation(len(r))
    half = np.zeros(len(r), bool)
    half[perm[: len(r) // 2]] = True
    cross, fold_w = np.zeros_like(S), []
    for tr in (half, ~half):
        wf = fit_ltr(S[tr], [c[tr] for c in Cs], r[tr])
        cross[~tr] = combine(wf, S[~tr], [c[~tr] for c in Cs])
        fold_w.append([round(float(x), 4) for x in wf])
    return cross, fold_w


def cut(idx, score, k):
    o = np.argsort(-score, 1, kind="stable")[:, :k]
    return np.take_along_axis(idx, o, 1), np.take_along_axis(score, o, 1)


def validate(ces: list):
    vi, vs, vg = val_cands(VAL_FIRST)
    ds = [np.load(RESULTS_DIR / "cands" / f"{ce}_val.npz") for ce in ces]
    Cs = [d["ce"].astype(np.float64) for d in ds]
    L = Cs[0].shape[1]
    I, S = vi[:, :L], vs[:, :L]
    for ce, d in zip(ces, ds):
        assert d["item_idx"].shape == I.shape and (d["item_idx"] == I).all(), f"{ce} val list differs from the first-stage top-{L}"
    r = gold_ranks(I, vg)
    w = fit_ltr(S, Cs, r)
    cross, fold_w = cross_fit(S, Cs, r)
    ks = (1, 10, 30)
    ce_names = ["cross_encoder"] if len(ces) == 1 else [f"cross_encoder:{ce}" for ce in ces]
    val = {"candidates": f"{VAL_FIRST} top-{L}", "n_queries": int(len(vg)), "first_stage": summarize(gold_ranks(rerank(I, S), vg), ks),
           **{n: summarize(gold_ranks(rerank(I, C), vg), ks) for n, C in zip(ce_names, Cs)},
           "ltr_2fold": summarize(gold_ranks(rerank(I, cross), vg), ks)}
    # where the gains come from: share of each first-stage gold-rank bucket that ends in the top-10
    after = {name: gold_ranks(rerank(I, sc), vg) for name, sc in [("first_stage", S)] + list(zip(ce_names, Cs)) + [("ltr_2fold", cross)]}
    val["top10_by_first_stage_rank"] = {
        f"{lo + 1}-{hi}": {"n": int(((r >= lo) & (r < hi)).sum()),
                           **{name: round(float(np.mean((a[(r >= lo) & (r < hi)] >= 0) & (a[(r >= lo) & (r < hi)] < 10))), 4)
                              for name, a in after.items()}}
        for lo, hi in ((0, 1), (1, 10), (10, 20), (20, min(L, 50))) + (((50, L),) if L > 50 else ())}
    stacked = combine(w, S, Cs)
    return w, fold_w, val, I, stacked, vg


def gate(ces: list, tag: str, t0: float):
    """Val only: is the last cross-encoder worth the test pass? Writes results/<tag>_gate.json (GATE_RULE)."""
    runs = {"with": ces, "without": ces[:-1], "alone": ces[-1:]}
    vals, ws = {}, {}
    for k, c in runs.items():
        w, fold_w, vals[k], *_ = validate(c)
        ws[k] = {"w": [round(float(x), 4) for x in w], "w_folds": fold_w}
    r10 = {k: v["ltr_2fold"]["recall@10"] for k, v in vals.items()}
    gain = round(r10["with"] - r10["without"], 4)
    rec = {"rule": GATE_RULE, "gate_min": GATE_MIN, "gain": gain, "pass": bool(gain >= GATE_MIN - 1e-9),
           "val_ltr_2fold_recall@10": r10}
    config = {"cross_encoders": {k: c for k, c in runs.items()}, "weights": ws, "val_first_stage": VAL_FIRST}
    save_result(f"{tag}_gate", config, {"gate": rec, "val": vals}, runtime_sec=round(time.time() - t0, 1))
    print(f"[{tag}_gate] 2-fold val R@10 with {ces}: {r10['with']}, without {ces[-1]}: {r10['without']}, "
          f"{ces[-1]} alone: {r10['alone']} -> gain {gain}, pass={rec['pass']} (needs {GATE_MIN})")


def main():
    set_seed(42)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ce", default="M2_ce", help="cross-encoder experiment(s), comma-separated: results/cands/<ce>_{val,test}.npz")
    ap.add_argument("--tag", default="M3", help="submission prefix: <tag>_test_C2_ce_{ltr,ltr_csls_sinkhorn}")
    ap.add_argument("--gate", action="store_true", help="val only: write results/<tag>_gate.json (GATE_RULE) and stop")
    args = ap.parse_args()
    t0 = time.time()
    ces = args.ce.split(",")
    if args.gate:
        if len(ces) < 2:
            ap.error("--gate needs at least two cross-encoders (the last one is the candidate)")
        return gate(ces, args.tag, t0)
    w, fold_w, val, vI, vstack, vg = validate(ces)
    dces = [np.load(RESULTS_DIR / "cands" / f"{ce}_test.npz") for ce in ces]
    qids, idx = dces[0]["query_ids"].tolist(), dces[0]["item_idx"].astype(np.int64)
    for ce, d in zip(ces, dces):
        assert d["query_ids"].tolist() == qids and (d["item_idx"] == idx).all(), f"{ce} test lists differ from {ces[0]}"
    Cs = [d["ce"].astype(np.float64) for d in dces]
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
    stacked = combine(w, S, Cs)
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
    refs = {"T1": T1_REF, "CE": ces[-1], "M3": M3_REF, "M4": M4_REF, "M4k100": M4K100_REF}
    refs = {k: top10_of(v) for k, v in refs.items() if (SUBMISSION_DIR / f"{v}.csv").exists() and v not in names.values()}
    one = len(ces) == 1
    config = {"val_first_stage": VAL_FIRST, "val_cross_encoder": f"{ces[0]}_val" if one else [f"{c}_val" for c in ces],
              "test_first_stage": TEST_FIRST, "test_cross_encoder": f"{ces[0]}_test" if one else [f"{c}_test" for c in ces],
              "test_candidates": f"{T1_REF} top-{K}", "w_first_stage": round(float(w[0]), 4),
              "w_cross_encoder": round(float(w[1]), 4) if one else [round(float(x), 4) for x in w[1:]],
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
