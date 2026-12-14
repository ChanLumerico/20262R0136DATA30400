"""Experiment D (note 39): the val and test candidate lists at depth 200 instead of 100.

Why: with Q1 in the stack, a gold at first-stage ranks 51-100 still reaches the final top-10 in 40-55% of the V1 val
queries (67-70% in V2*), so the cut at 100 now costs recall. On val, ranks 101-200 hold 2.7% of the golds for C1 and
2.4% (V2*) / 3.6% (V1) for C2, the first stage of the test lists.
Lists (ranks 1-100 are the stored lists, unchanged, so every stored cross-encoder score stays aligned):
  val   C1 (z_d + 0.2 z_b) top-200                              -> results/cands/C1_B3_alpha0.2_d200_val.npz
  test  the #31 lists (C2 top-100 in T1 order), then C2 ranks 101-200 in C2 order
                                                                -> results/cands/T1_test_C2_B3_a0.2_w0.3_t4_d200.npz
The first stage is recomputed (src.fusion, the same dense top-100 and BM25) and must reproduce the stored top-100.

Experiment U (--union-dense K, note 40): after the depth-D list, append the first K items of the dense (B3) top-100 that
the list misses, in dense order, and fill up to K with first-stage ranks D+1, D+2, ... when fewer are missing. Why: 33% of
the val golds missing from the C1 top-100 are in the B3 top-100 (the BM25 term pushes them out); C1 top-200 holds 92.5%
of the val golds, C1 top-200 + 30 B3 items 94.2%. Every list keeps the depth-D list as its prefix.
  val   -> results/cands/C1_B3_alpha0.2_d{D}u{K}_val.npz      test -> results/cands/T1_test_C2_B3_a0.2_w0.3_t4_d{D}u{K}.npz
Usage: python -m src.deepen [--depth 200] [--union-dense 30]
"""
import argparse
import time

import numpy as np

from src.common import RESULTS_DIR, set_seed
from src.exp_a7 import item_review_docs
from src.fusion import Fuser, load_dense
from src.lexical import N_REVIEWS, Workspace

DENSE = "B3_ft_msmarco_listwise"
VAL_IN, VAL_OUT = "C1_B3_alpha0.2_val", "C1_B3_alpha0.2_d{d}_val"
TEST_C2, TEST_IN, TEST_OUT = "C2_test_B3_a0.2_w0.3_t4", "T1_test_C2_B3_a0.2_w0.3_t4_csls_sinkhorn", "T1_test_C2_B3_a0.2_w0.3_t4_d{d}"


def stored(name: str, qids: list):
    d = np.load(RESULTS_DIR / "cands" / f"{name}.npz")
    pos = {q: i for i, q in enumerate(d["query_ids"].tolist())}
    rows = np.array([pos[q] for q in qids])
    return d["item_idx"][rows].astype(np.int64), d["scores"][rows].astype(np.float32)


def exact_scores(f: Fuser, R, d_idx, d_z, cands: np.ndarray, alpha: float, w: float, tau: float, batch: int = 256) -> np.ndarray:
    """First-stage score z_d + alpha z_b (+ w max(0, z_r - tau) for items with train reviews) of the given candidates."""
    col = np.full(f.ws.corpus.n_docs, -1)
    col[f.exp_idx] = np.arange(len(f.exp_idx))
    out = np.empty(cands.shape, np.float32)
    for s in range(0, len(cands), batch):
        e = min(len(cands), s + batch)
        Rb = R[s * N_REVIEWS:e * N_REVIEWS]
        zd, zb, _, zr = f.components(Rb, d_idx[s:e], d_z[s:e], Rb, N_REVIEWS)
        c = cands[s:e]
        F = np.take_along_axis(zd, c, 1) + alpha * np.take_along_axis(zb, c, 1)
        if w:
            cc = col[c]
            has = cc >= 0
            z = np.zeros(c.shape, np.float32)
            z[has] = zr[np.nonzero(has)[0], cc[has]]
            F = F + w * np.where(has, np.maximum(z - tau, 0.0), 0.0)
        out[s:e] = F
    return out


def union_extras(base: np.ndarray, dense: np.ndarray, first: np.ndarray, k: int):
    """Per query: the first k dense items missing from `base`, filled up with the `first`-stage order beyond `base`."""
    ex, n_dense = np.empty((len(base), k), np.int64), np.empty(len(base), np.int64)
    for i, (b, d, f) in enumerate(zip(base.tolist(), dense.tolist(), first.tolist())):
        seen = set(b)
        row = [x for x in d if x not in seen][:k]
        n_dense[i] = len(row)
        seen.update(row)
        row += [x for x in f if x not in seen][:k - len(row)]
        assert len(row) == k
        ex[i] = row
    return ex, n_dense


def main():
    set_seed(42)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depth", type=int, default=200)
    ap.add_argument("--union-dense", type=int, default=0, metavar="K", help="experiment U: append K dense top-100 items (see above)")
    args = ap.parse_args()
    t0, D, K = time.time(), args.depth, args.union_dense
    tag = f"{D}u{K}" if K else f"{D}"
    ws = Workspace(train_reviews=True)
    all5 = tuple(range(N_REVIEWS))

    # val: C1 does not use the review route, so the review documents do not matter (V1, as in src.fusion)
    dv_idx, dv_z = load_dense(DENSE, "val", ws.val_qids, False)
    fv = Fuser(ws, item_review_docs(ws, lambda p: () if ws.train_is_val[p] else all5))
    idx, sc = fv.run(ws.R_val, dv_idx, dv_z, {"C1": ("lin", 0.2, 0.0, 0.0)})["C1"]
    old, _ = stored(VAL_IN, ws.val_qids)
    same = (idx[:, :old.shape[1]] == old).mean()
    print(f"[deepen] val: recomputed C1 top-{old.shape[1]} equals the stored lists at {same:.5f} of the slots ({time.time() - t0:.0f}s)", flush=True)
    assert same == 1.0, "the recomputed first stage differs from the stored val lists"
    vI, vS = idx[:, :D].astype(np.int64), sc[:, :D]
    if K:
        assert (np.diff(dv_z, axis=1) <= 1e-6).all(), "the dense lists are not in score order"
        ex, nd = union_extras(vI, dv_idx, idx, K)
        chk = exact_scores(fv, ws.R_val, dv_idx, dv_z, vI[:64], 0.2, 0.0, 0.0)
        assert np.abs(chk - vS[:64]).max() < 1e-3, "exact first-stage scores do not reproduce the fused lists"
        vI, vS = np.concatenate([vI, ex], 1), np.concatenate([vS, exact_scores(fv, ws.R_val, dv_idx, dv_z, ex, 0.2, 0.0, 0.0)], 1)
        print(f"[deepen] val: {K} extras per query, from the dense top-100 {nd.mean():.1f} on average "
              f"(all {K} for {np.mean(nd == K):.3f} of the queries) ({time.time() - t0:.0f}s)", flush=True)
    assert all(len(set(r)) == vI.shape[1] for r in vI.tolist())
    out = VAL_OUT.format(d=tag)
    np.savez_compressed(RESULTS_DIR / "cands" / f"{out}.npz", query_ids=np.array(ws.val_qids), item_idx=vI.astype(np.int32),
                        scores=vS.astype(np.float16))
    print(f"[deepen] wrote results/cands/{out}.npz", flush=True)

    # test: C2 with every train item carrying its 5 reviews; ranks 1-100 keep the T1 order of the #31 lists
    dt_idx, dt_z = load_dense(DENSE, "test", ws.test_qids, False)
    ft = Fuser(ws, item_review_docs(ws, lambda p: all5))
    idx, sc = ft.run(ws.R_test, dt_idx, dt_z, {"C2": ("lin", 0.2, 0.3, 4.0)})["C2"]
    c2, _ = stored(TEST_C2, ws.test_qids)
    t1, _ = stored(TEST_IN, ws.test_qids)
    k = t1.shape[1]
    same = (idx[:, :k] == c2).mean()
    same_set = np.mean([set(a) == set(b) for a, b in zip(idx[:, :k], t1)])
    print(f"[deepen] test: recomputed C2 top-{k} equals the stored C2 at {same:.5f} of the slots; same set as the T1 lists "
          f"for {same_set:.5f} of the queries ({time.time() - t0:.0f}s)", flush=True)
    assert same == 1.0 and same_set == 1.0, "the recomputed first stage differs from the stored test lists"
    deep = np.concatenate([t1, idx[:, k:D]], 1)
    tS = np.concatenate([np.full((len(deep), k), np.nan, np.float32), sc[:, k:D]], 1)
    if K:
        ex, nd = union_extras(deep, dt_idx, idx, K)
        deep = np.concatenate([deep, ex], 1)
        tS = np.concatenate([tS, exact_scores(ft, ws.R_test, dt_idx, dt_z, ex, 0.2, 0.3, 4.0)], 1)
        print(f"[deepen] test: {K} extras per query, from the dense top-100 {nd.mean():.1f} on average "
              f"(all {K} for {np.mean(nd == K):.3f} of the queries) ({time.time() - t0:.0f}s)", flush=True)
    assert all(len(set(r)) == deep.shape[1] for r in deep.tolist())
    out = TEST_OUT.format(d=tag)
    np.savez_compressed(RESULTS_DIR / "cands" / f"{out}.npz", query_ids=np.array(ws.test_qids), item_idx=deep.astype(np.int32),
                        scores=tS.astype(np.float16))
    print(f"[deepen] wrote results/cands/{out}.npz (scores: NaN for the T1-ordered ranks 1-{k}, C2 beyond) in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
