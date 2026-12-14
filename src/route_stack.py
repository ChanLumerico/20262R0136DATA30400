"""Experiment R1: a route-aware learning-to-rank stack (train-review route + review times), fitted on the mixture of the
two validation scenarios.

Why (diagnosis, 2026-12-13, note 35): about half of the test golds are train items. With all 20k train items masked,
BM25 scored 0.275 on Kaggle; on val with the train-split items masked it scores 0.561, so 1 - 0.275 / 0.561 = 0.51 of
the test golds are train items. Those items come with five other reviews of the same product, but #31 uses them only
through the first-stage bonus 0.3 max(0, z_r - 4), whose weight was picked on Kaggle; the stack and the cross-encoders
were fitted on val queries whose gold has no reviews. Review times are used nowhere, yet they separate one product from
another: the median-time gap between two review subsets of one product is <= 1 year for 73% of the products, against
29% for the best-ranked wrong train item of a val query. With that gap as an independent witness, only about 57% of
the #31 top-1 train items are correct.

Stack: the conditional logit of src.stack (#31) with more features per candidate item d of query q:
  s        first-stage score without the route: C1 = z_d + 0.2 z_b (src.fusion)
  c_k      cross-encoder logits (--ce, e.g. M4k100_ce, M5k100_ce)
  has      d carries train reviews (a document for the review route)
  h_t      max(0, z_r - t) for t in ROUTE_KNOTS: a piecewise-linear function of the route z-score (BM25 of the query
           reviews against d's train reviews, standardized over the items that carry reviews)
  gap_b    review-time gap bins: |median year of the query reviews - median year of d's train reviews| in
           [0.5, 1), [1, 2), [2, 4), [4, inf) (the bin [0, 0.5) is the reference, absorbed by `has`)
  rating   |mean rating of the query reviews - mean rating of d's train reviews|
  dr_t     (--features ...,dr) max(0, z_dr - t) for t in DR_KNOTS: the dense review route of note 15 (B3 encoder, cosine
           of the query reviews and d's train reviews, z-scored over the items with reviews; top-100 stored, 0 beyond)
  tmin_b   (--features ...,tmin) bins of the smallest gap between one query review and one of d's train reviews
  r2r      (--features ...,r2r) the review-to-review cross-encoder logit of src.r2r (experiment R2: the query reviews
           against d's train reviews, scored jointly), and r2r_gap = r2r - its maximum over the query's candidates
           with reviews (0 for the best one); the R2 scores cover the same lists and scenarios (results/cands/R2_r2r_*)
The route, time and rating features are 0 for items without train reviews.
Fitted on 2 x 2,000 val query instances (maximum likelihood of the gold over each candidate list):
  V1   the gold carries no train reviews; the train-split items carry their 5 reviews (src.fusion, scenario V1)
  V2*  the gold and the other val items carry their reviews 3-4; the route, time and rating features of the query use
       only its reviews 0-2 (no review is on both sides); s and c_k still use all 5 reviews against the catalog text
       (src.fusion, scenario V2*). Weaker than test, where both sides have 5 reviews.
  Equal weight on the two scenarios matches the test mixture estimated above (0.51).
Candidates: val = the C1 top-100 lists that the cross-encoders scored; test = the #31 lists (C2 top-100).
Validation: 2-fold cross-fitting by query (both scenario copies of a query in the same fold; the halves of
src.stack.cross_fit). Baseline: the #31 features (s with the heuristic route bonus, c_k) fitted in the same way.
Test: the weights fitted on all 4,000 instances, then T1 (CSLS -> capacity Sinkhorn) as in #31.
Usage: python -m src.route_stack --ce M4k100_ce,M5k100_ce --tag R1
"""
import argparse
import json
import time

import numpy as np
from scipy.optimize import minimize

from src.common import RESULTS_DIR, ROOT, SUBMISSION_DIR, TOP_K, load_all, load_split, save_result, set_seed, write_submission
from src.exp_a7 import V2_DOC_REVIEWS, V2_QUERY_REVIEWS, item_review_docs, review_rows
from src.fusion import Fuser, load_dense
from src.lexical import N_REVIEWS, Workspace
from src.metrics import gold_ranks, summarize
from src.transductive import csls, fit_beta, method_scores, rerank

DENSE = "B3_ft_msmarco_listwise"
ALPHA, ROUTE_W, ROUTE_TAU = 0.2, 0.3, 4.0          # C1 / C2 fusion of #31 (src.fusion)
ROUTE_KNOTS = (2.0, 3.0, 4.0, 5.0)
DR_KNOTS = (3.0, 4.0, 5.0)
TMIN_EDGES = (0.1, 0.25, 0.5, 1.0)                  # years
DR_EXP = "DR_B3_ft_msmarco_listwise_cos"
R2R_EXP = "R2_r2r"
GAP_EDGES = (0.5, 1.0, 2.0, 4.0)                    # years
YEAR = 365.25 * 86400 * 1000                        # review timestamps are in milliseconds
L2 = 1e-4
FEATURES_ROUTE = (["has"] + [f"route_hinge_{t:g}" for t in ROUTE_KNOTS]
                  + [f"gap_{lo:g}_{hi:g}" for lo, hi in zip(GAP_EDGES, GAP_EDGES[1:] + (np.inf,))] + ["rating_gap"])


def route_components(fz: Fuser, R, d_idx, d_z, R_rev, n_rev, cands: np.ndarray, batch: int = 256):
    """C1 score and route z-score of every candidate (NaN z_r for items without train reviews)."""
    col = np.full(fz.ws.corpus.n_docs, -1)
    col[fz.exp_idx] = np.arange(len(fz.exp_idx))
    n, L = cands.shape
    s1, zr = np.empty((n, L)), np.full((n, L), np.nan)
    for s in range(0, n, batch):
        e = min(n, s + batch)
        zd, zb, _, z = fz.components(R[s * N_REVIEWS:e * N_REVIEWS], d_idx[s:e], d_z[s:e], R_rev[s * n_rev:e * n_rev], n_rev)
        c = cands[s:e]
        s1[s:e] = np.take_along_axis(zd, c, 1) + ALPHA * np.take_along_axis(zb, c, 1)
        cc = col[c]
        has = cc >= 0
        zr[s:e][has] = z[np.nonzero(has)[0], cc[has]]
    return s1, zr


def bins(x, has, edges):
    hi = edges[1:] + (np.inf,)
    return [(has & (x >= lo) & (x < h)).astype(np.float64) for lo, h in zip(edges, hi)]


def route_features(zr, gap, rgap, groups, zdr=None, tmin=None, r2r=None) -> np.ndarray:
    has = ~np.isnan(zr)
    z = np.where(has, zr, 0.0)
    f = [has.astype(np.float64)] + [np.where(has, np.maximum(z - t, 0.0), 0.0) for t in ROUTE_KNOTS]
    f += bins(gap, has, GAP_EDGES)
    f.append(np.where(has, rgap, 0.0))
    if "dr" in groups:  # beyond the stored top-100 (NaN) the hinge is 0: the 100th z is about 3 (note 15)
        zd = np.nan_to_num(zdr, nan=-np.inf)
        f += [np.where(has, np.maximum(zd - t, 0.0), 0.0) for t in DR_KNOTS]
    if "tmin" in groups:
        f += bins(tmin, has, TMIN_EDGES)
    if "r2r" in groups:  # NaN: the candidate carries no reviews in this scenario
        hr = ~np.isnan(r2r)
        top = np.where(hr, r2r, -np.inf).max(1, keepdims=True)
        top = np.where(np.isfinite(top), top, 0.0)
        f += [np.where(hr, r2r, 0.0), np.where(hr, np.nan_to_num(r2r) - top, 0.0)]
    return np.stack(f, -1)


def feature_names(groups) -> list:
    names = list(FEATURES_ROUTE)
    if "dr" in groups:
        names += [f"dr_hinge_{t:g}" for t in DR_KNOTS]
    if "tmin" in groups:
        names += [f"tmin_{lo:g}_{hi:g}" for lo, hi in zip(TMIN_EDGES, TMIN_EDGES[1:] + (np.inf,))]
    if "r2r" in groups:
        names += ["r2r", "r2r_gap"]
    return names


def load_ces(ces: list, split: str, qids: list):
    """Candidate lists (those of the deepest cross-encoder file) and every cross-encoder's logits, aligned by query.
    A shallower file must hold the same items in its first ranks; its deeper ranks are NaN (note 39)."""
    ds = [np.load(RESULTS_DIR / "cands" / f"{c}_{split}.npz") for c in ces]
    rows = [np.array([pos[q] for q in qids]) for pos in ({q: i for i, q in enumerate(d["query_ids"].tolist())} for d in ds)]
    depths = [d["item_idx"].shape[1] for d in ds]
    k0 = int(np.argmax(depths))
    I = ds[k0]["item_idx"][rows[k0]].astype(np.int64)
    C = []
    for c, d, r, k in zip(ces, ds, rows, depths):
        assert (d["item_idx"][r].astype(np.int64) == I[:, :k]).all(), f"{c}: lists differ from the first {k} ranks"
        x = np.full(I.shape, np.nan)
        x[:, :k] = d["ce"][r]
        C.append(x)
    return I, C, len(set(depths)) > 1


def ce_block(C: list, mixed: bool) -> np.ndarray:
    """Cross-encoder features: the logits (0 where a shallower cross-encoder did not score the candidate) and, when
    the depths differ, `ce_short` = 1 for those candidates."""
    X = np.stack([np.nan_to_num(c, nan=0.0) for c in C], -1)
    if mixed:
        X = np.concatenate([X, np.isnan(np.stack(C, -1)).any(-1, keepdims=True).astype(np.float64)], -1)
    return X


def r2r_scores(exp: str, split: str, qids: list, cands: np.ndarray) -> np.ndarray:
    """R2 logits of every candidate (NaN: no reviews), from results/cands/<exp>_{split}.npz (same lists)."""
    d = np.load(RESULTS_DIR / "cands" / f"{exp}_{split}.npz")
    pos = {q: i for i, q in enumerate(d["query_ids"].tolist())}
    rows = np.array([pos[q] for q in qids])
    assert (d["item_idx"][rows].astype(np.int64) == cands).all(), split
    return d["r2r"][rows].astype(np.float64)


def dense_route(split: str, qids: list, cands: np.ndarray) -> np.ndarray:
    """z_dr of every candidate from the stored dense review route top-100 (NaN beyond)."""
    d = np.load(RESULTS_DIR / "cands" / f"{DR_EXP}_{split}.npz")
    pos = {q: i for i, q in enumerate(d["query_ids"].tolist())}
    rows = np.array([pos[q] for q in qids])
    idx = d["item_idx"][rows].astype(np.int64)
    z = (d["scores"][rows].astype(np.float64) - d["score_mean"][rows, None]) / d["score_std"][rows, None]
    o = np.argsort(idx, 1)
    idx, z = np.take_along_axis(idx, o, 1), np.take_along_axis(z, o, 1)
    p = np.stack([np.searchsorted(a, b) for a, b in zip(idx, cands)]).clip(max=idx.shape[1] - 1)
    hit = np.take_along_axis(idx, p, 1) == cands
    return np.where(hit, np.take_along_axis(z, p, 1), np.nan)


def min_gap(q_times: np.ndarray, item_times: np.ndarray, cands: np.ndarray) -> np.ndarray:
    """Smallest |time gap| between a query review and a train review of the candidate (q_times: n x a, item_times:
    N x b with NaN padding)."""
    it = item_times[cands]                                  # n x L x b
    d = np.abs(q_times[:, None, :, None] - it[:, :, None, :])
    return np.nanmin(d.reshape(*d.shape[:2], -1), -1) if np.isfinite(it).any() else np.full(cands.shape, np.nan)


def times(qs: list, reviews) -> tuple:
    """(median year, mean rating) of the selected reviews of each query."""
    t = np.array([np.median([q["reviews"][j]["timestamp"] for j in reviews]) for q in qs]) / YEAR
    r = np.array([np.mean([q["reviews"][j]["rating"] for j in reviews]) for q in qs])
    return t, r


def gaps(qt, qr, it, ir, cands):
    """|time gap| and |rating gap| between each query and each candidate (NaN for items without reviews)."""
    return np.abs(qt[:, None] - it[cands]), np.abs(qr[:, None] - ir[cands])


# ----------------------------------------------------------------------------- conditional logit with any features
def nll_grad(w, F, r):
    Z = F @ w
    Z = Z - Z.max(1, keepdims=True)
    P = np.exp(Z)
    P /= P.sum(1, keepdims=True)
    rows = np.arange(len(r))
    loss = -np.mean(np.log(P[rows, r] + 1e-300)) + L2 * w @ w
    grad = -np.mean(F[rows, r] - np.einsum("ql,qlp->qp", P, F), 0) + 2 * L2 * w
    return loss, grad


def fit(F, r) -> np.ndarray:
    m = r >= 0
    w0 = np.zeros(F.shape[-1])
    w0[0] = 1.0
    return minimize(nll_grad, w0, args=(F[m], r[m]), jac=True, method="L-BFGS-B").x


def halves(n: int, seed: int = 42) -> np.ndarray:
    """The two halves of src.stack.cross_fit (same permutation of the val queries)."""
    perm = np.random.default_rng(seed).permutation(n)
    h = np.zeros(n, bool)
    h[perm[: n // 2]] = True
    return h


def cross_scores(Fs: dict, rs: dict, half: np.ndarray):
    """2-fold cross-fitted scores per scenario; each fold is fitted on both scenario copies of its training queries."""
    out = {k: np.zeros(F.shape[:2]) for k, F in Fs.items()}
    ws = []
    for tr in (half, ~half):
        w = fit(np.concatenate([F[tr] for F in Fs.values()]), np.concatenate([rs[k][tr] for k in Fs]))
        ws.append([round(float(x), 4) for x in w])
        for k, F in Fs.items():
            out[k][~tr] = F[~tr] @ w
    return out, ws


def main():
    set_seed(42)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ce", default="M4k100_ce,M5k100_ce", help="cross-encoder experiments: results/cands/<ce>_{val,test}.npz")
    ap.add_argument("--tag", default="R1")
    ap.add_argument("--val-only", action="store_true", help="stop after the validation table")
    ap.add_argument("--r2r", default=R2R_EXP, help="R2 scores for the r2r features: results/cands/<id>_{V1,V2s,test}.npz")
    ap.add_argument("--features", default="route,time,rating", help="feature groups: route,time,rating[,dr][,tmin][,r2r]")
    args = ap.parse_args()
    t0 = time.time()
    ces, groups = args.ce.split(","), set(args.features.split(","))
    catalog, train, test, _ = load_all()
    ws = Workspace(train_reviews=True)
    is_val, all5 = ws.train_is_val, tuple(range(N_REVIEWS))
    val_pos = np.where(is_val)[0]
    val_q = [train[p] for p in val_pos]
    assert [q["query_id"] for q in val_q] == ws.val_qids
    N = ws.corpus.n_docs
    vI, vC, mixed = load_ces(ces, "val", ws.val_qids)
    vCB = ce_block(vC, mixed)
    vg = ws.val_gold
    vr = gold_ranks(vI, vg)

    # item-side review times and ratings per scenario (NaN: no train reviews)
    def item_stats(reviews_of):
        it, ir, iall = np.full(N, np.nan), np.full(N, np.nan), np.full((N, N_REVIEWS), np.nan)
        for p, q in enumerate(train):
            sel = reviews_of(p)
            if sel:
                ts = [q["reviews"][j]["timestamp"] / YEAR for j in sel]
                it[ws.train_item_idx[p]] = np.median(ts)
                ir[ws.train_item_idx[p]] = np.mean([q["reviews"][j]["rating"] for j in sel])
                iall[ws.train_item_idx[p], :len(ts)] = ts
        return it, ir, iall

    def query_times(qs, reviews):
        return np.array([[q["reviews"][j]["timestamp"] / YEAR for j in reviews] for q in qs])

    scen = {
        "V1": (lambda p: () if is_val[p] else all5, None, N_REVIEWS, all5),
        "V2s": (lambda p: V2_DOC_REVIEWS if is_val[p] else all5, ws.R_train[review_rows(val_pos, V2_QUERY_REVIEWS)],
                len(V2_QUERY_REVIEWS), V2_QUERY_REVIEWS),
    }
    dv_idx, dv_z = load_dense(DENSE, "val", ws.val_qids, False)
    feats, base, rs = {}, {}, {}
    for name, (docs_of, R_rev, n_rev, q_reviews) in scen.items():
        fz = Fuser(ws, item_review_docs(ws, docs_of))
        s1, zr = route_components(fz, ws.R_val, dv_idx, dv_z, ws.R_val if R_rev is None else R_rev, n_rev, vI)
        qt, qr = times(val_q, q_reviews)
        it, ir, iall = item_stats(docs_of)
        gap, rgap = gaps(qt, qr, it, ir, vI)
        zdr = dense_route(name, ws.val_qids, vI) if "dr" in groups else None
        tmin = min_gap(query_times(val_q, q_reviews), iall, vI) if "tmin" in groups else None
        rr = r2r_scores(args.r2r, name, ws.val_qids, vI) if "r2r" in groups else None
        if rr is not None:
            assert (np.isnan(rr) == np.isnan(zr)).all(), f"{name}: R2 and route disagree on which items carry reviews"
        feats[name] = np.concatenate([s1[..., None], vCB, route_features(zr, gap, rgap, groups, zdr, tmin, rr)], -1)
        s2 = s1 + ROUTE_W * np.where(np.isnan(zr), 0.0, np.maximum(zr - ROUTE_TAU, 0.0))
        base[name] = np.concatenate([s2[..., None], vCB], -1)
        rs[name] = vr
        print(f"[{args.tag}] {name}: features {feats[name].shape} ({time.time() - t0:.0f}s)", flush=True)
    names = ["s_C1"] + [f"ce:{c}" for c in ces] + (["ce_short"] if mixed else []) + feature_names(groups)

    half = halves(len(vg))
    ks = (1, 10, 30)
    table = {}
    for label, Fs in (("baseline_31_features", base), ("route_stack", feats)):
        sc, fw = cross_scores(Fs, rs, half)
        table[label] = {"w_folds": fw, **{k: summarize(gold_ranks(rerank(vI, sc[k]), vg), ks) for k in Fs}}
        r10 = [table[label][k]["recall@10"] for k in Fs]
        table[label]["mean_recall@10"] = round(float(np.mean(r10)), 4)
        print(f"[{args.tag}] {label}: V1 {r10[0]:.4f} V2* {r10[1]:.4f} mean {np.mean(r10):.4f}", flush=True)
        if label == "route_stack":  # cross-fitted val scores, for error analysis and the report's cases
            np.savez_compressed(RESULTS_DIR / "cands" / f"{args.tag}_val_scores.npz", query_ids=np.array(ws.val_qids),
                                item_idx=vI.astype(np.int32), **{k: v.astype(np.float32) for k, v in sc.items()})
    # the #31 stack itself: fitted on V1 only (C1 without the route bonus), applied with the bonus
    sc31 = {k: np.zeros(vI.shape) for k in base}
    for tr in (half, ~half):
        w31 = fit(np.concatenate([np.concatenate([feats["V1"][..., :1], vCB], -1)[tr]]), vr[tr])
        for k in base:
            sc31[k][~tr] = base[k][~tr] @ w31
    table["stack_31_as_is"] = {k: summarize(gold_ranks(rerank(vI, sc31[k]), vg), ks) for k in base}
    table["stack_31_as_is"]["mean_recall@10"] = round(float(np.mean([table["stack_31_as_is"][k]["recall@10"] for k in base])), 4)
    print(f"[{args.tag}] #31 stack as is: V1 {table['stack_31_as_is']['V1']['recall@10']:.4f} "
          f"V2* {table['stack_31_as_is']['V2s']['recall@10']:.4f}", flush=True)
    w_all = fit(np.concatenate(list(feats.values())), np.concatenate(list(rs.values())))
    weights = dict(zip(names, [round(float(x), 4) for x in w_all]))
    print(f"[{args.tag}] weights (all val): {weights}", flush=True)
    config = {"cross_encoders": ces, "feature_groups": sorted(groups), "r2r": args.r2r if "r2r" in groups else None, "dense": DENSE, "alpha": ALPHA, "route_knots": ROUTE_KNOTS, "gap_edges_years": GAP_EDGES,
              "l2": L2, "features": names, "val_candidates": "C1 top-100 (cross-encoder lists)",
              "scenarios": "V1 + V2* (equal weight)", "folds": "src.stack.cross_fit halves (seed 42)"}
    if args.val_only:
        save_result(f"{args.tag}_val", config, {"val": table, "weights": weights}, runtime_sec=round(time.time() - t0, 1))
        return

    # ---------------- test: all 20k train items carry their 5 reviews; the #31 lists (C2 top-100)
    qids = ws.test_qids
    tI, tC, mixed_t = load_ces(ces, "test", qids)
    assert mixed_t == mixed, "val and test cross-encoder depths differ"
    dt_idx, dt_z = load_dense(DENSE, "test", qids, False)
    fz = Fuser(ws, item_review_docs(ws, lambda p: all5))
    s1, zr = route_components(fz, ws.R_test, dt_idx, dt_z, ws.R_test, N_REVIEWS, tI)
    qt, qr = times(test, all5)
    it, ir, iall = item_stats(lambda p: all5)
    gap, rgap = gaps(qt, qr, it, ir, tI)
    zdr = dense_route("test", qids, tI) if "dr" in groups else None
    tmin = min_gap(query_times(test, all5), iall, tI) if "tmin" in groups else None
    rr = r2r_scores(args.r2r, "test", qids, tI) if "r2r" in groups else None
    if rr is not None:
        assert (np.isnan(rr) == np.isnan(zr)).all(), "test: R2 and route disagree on which items carry reviews"
    Ft = np.concatenate([s1[..., None], ce_block(tC, mixed), route_features(zr, gap, rgap, groups, zdr, tmin, rr)], -1)
    stacked = Ft @ w_all

    # T1 as in #31: beta fitted on the val stacked scores (both scenarios)
    vS = np.concatenate([F @ w_all for F in feats.values()])
    vII, vgg = np.concatenate([vI, vI]), np.concatenate([vg, vg])
    beta, beta_csls = fit_beta(vS, vII, vgg), fit_beta(csls(vII, vS), vII, vgg)
    scores = {"ltr": stacked, "ltr_csls_sinkhorn": method_scores(tI, stacked, beta, beta_csls)["csls_sinkhorn"]}
    ids = [c["item_id"] for c in catalog]
    train_items = set(ws.train_item_idx.tolist())
    item_t = it
    diag = {}
    for m, sc in scores.items():
        new = rerank(tI, sc)
        name = f"{args.tag}_test_route_{m}"
        preds = {q: [ids[j] for j in row[:TOP_K]] for q, row in zip(qids, new)}
        path = SUBMISSION_DIR / f"{name}.csv"
        write_submission(preds, [{"query_id": q} for q in qids], set(ids), path)
        top1 = new[:, 0]
        is_tr = np.array([j in train_items for j in top1])
        g = np.abs(qt - item_t[top1])[is_tr]
        diag[m] = {"submission": str(path.relative_to(ROOT)), "top1_train_item_share": round(float(is_tr.mean()), 4),
                   "top1_train_time_gap_le_1y": round(float(np.mean(g <= 1.0)), 4)}
    ref = (SUBMISSION_DIR / "M5_test_C2_ce_ltr_csls_sinkhorn.csv").read_text().splitlines()[1:]
    item_of = {c["item_id"]: k for k, c in enumerate(catalog)}
    qpos = {q: i for i, q in enumerate(qids)}
    ref10 = np.zeros((len(qids), TOP_K), np.int64)
    for line in ref:
        f = line.split(",")
        ref10[qpos[f[0]]] = [item_of[x] for x in f[1:]]
    new = rerank(tI, scores["ltr_csls_sinkhorn"])
    diag["vs_31"] = {"top1_same": round(float(np.mean(new[:, 0] == ref10[:, 0])), 4),
                     "top10_overlap": round(float(np.mean([len(set(a[:TOP_K]) & set(b)) for a, b in zip(new, ref10)]) / TOP_K), 4)}
    print(f"[{args.tag}] test diagnostics: {json.dumps(diag)}", flush=True)
    config.update({"test_candidates": f"{ces[0]}_test lists (#31, C2 top-100)", "beta": round(beta, 4), "beta_csls": round(beta_csls, 4)})
    save_result(args.tag, config, {"val": table, "weights": weights}, runtime_sec=round(time.time() - t0, 1), test_diagnostics=diag)
    for m in scores:  # one record per submission file (as src.stack); the Kaggle score is filled in by hand
        save_result(f"{args.tag}_test_route_{m}", config | {"method": m, "source": args.tag},
                    {"val_route_stack": table["route_stack"], "kaggle_public_recall@10": None},
                    submission=diag[m]["submission"], diagnostics=diag[m] | diag["vs_31"])
    print(f"[{args.tag}] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
