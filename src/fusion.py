"""Experiment C: score fusion of fine-tuned dense retrieval (B3), BM25 (best of A) and the train-review route (A7).

Every component is standardized per query (z-score):
  z_d  dense score, standardized over the whole catalog on AWS. Only the saved top-100 are known; every other
       item gets the 100th score of that query (an upper bound), so beyond the dense top-100 the other terms decide.
  z_b  BM25 (k1=3.0, b=1.0, binary query weights), standardized over all 50k items
  z_r  BM25 against the item's own train reviews, standardized over the expanded (train) items only
fused = z_d + alpha * z_b + w * max(0, z_r - tau)

C1  alpha grid with w = 0, plus an RRF baseline; selected on unmasked validation (val golds are unseen by B3).
C2  adds the review route to the best C1, judged on two validation scenarios:
    V1   val golds carry no train reviews (cost of the route for test queries whose gold is not a train item)
    V2*  val golds carry reviews 3-4; the review route queries with reviews 0-2 only, while dense and BM25 use all
         5 reviews (they compare against catalog text, so there is no leakage). Only the review route is weakened
         relative to test (3 vs 2 reviews instead of 5 vs 5), so V2* is pessimistic for it.
    Selection: mean of V1 and V2* Recall@10 (about half of test golds are train items: a rough estimate).
Usage: python -m src.fusion [--dense B3_ft_msmarco_listwise] [--limit N]
       python -m src.fusion --test-only --test-variants 0.2:4,0.3:5   # extra C2 test files, alpha from the summary
"""
import argparse
import json
import time

import numpy as np
import scipy.sparse as sp

from src.common import RESULTS_DIR, ROOT, SMOKE_DIR, SUBMISSION_DIR, TOP_K, save_result, set_seed, write_submission
from src.exp_a7 import BASE, V2_DOC_REVIEWS, V2_QUERY_REVIEWS, item_review_docs, review_rows
from src.lexical import N_REVIEWS, LexicalRetriever, Workspace, _bm25_doc_weights, topk
from src.metrics import gold_ranks, summarize

ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)
REVIEW = tuple((w, tau) for w in (0.1, 0.2, 0.3, 0.5, 1.0) for tau in (3.0, 4.0, 5.0))
N_TEST_C2 = 2  # C2 variants written as test submissions (top by mean of V1 and V2*)
RRF_K = 60
DEPTH = 1000
SAVE_DEPTH = 100


def standardize(S: np.ndarray) -> np.ndarray:
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)


def load_dense(exp: str, split: str, qids: list, smoke: bool):
    d = np.load((SMOKE_DIR if smoke and not (RESULTS_DIR / "cands" / f"{exp}_{split}.npz").exists() else RESULTS_DIR)
                / "cands" / f"{exp}_{split}.npz")
    pos = {q: i for i, q in enumerate(d["query_ids"].tolist())}
    rows = np.array([pos[q] for q in qids])
    z = (d["scores"][rows].astype(np.float32) - d["score_mean"][rows, None]) / d["score_std"][rows, None]
    return d["item_idx"][rows], z


class Fuser:
    def __init__(self, ws: Workspace, review_docs: sp.csr_matrix):
        self.ws = ws
        self.bm25 = LexicalRetriever(ws.corpus, BASE)
        self.WT_rev = sp.csr_matrix(_bm25_doc_weights(review_docs, BASE.k1, BASE.b).T, dtype=np.float32)
        self.exp_idx = np.where(np.diff(review_docs.indptr) > 0)[0]

    def components(self, R, d_idx, d_z, R_rev, n_rev_rev):
        """Full (B x N) z_d, z_b, BM25 scores, and (B x n_expanded) z_r for one block of queries.
        R (5 reviews per query) feeds BM25; R_rev (n_rev_rev reviews per query) feeds the review route."""
        b, N = d_idx.shape[0], self.ws.corpus.n_docs
        Sb = self.bm25.score_block(R, N_REVIEWS)
        agg = sp.kron(sp.eye(b, format="csr"), np.ones((1, n_rev_rev)), format="csr").astype(np.float32)
        Q = self.bm25._weigh_queries((agg @ R_rev).tocsr())
        zr = standardize((Q @ self.WT_rev).toarray()[:, self.exp_idx])
        zd = np.repeat(d_z[:, -1:], N, axis=1)
        np.put_along_axis(zd, d_idx.astype(np.int64), d_z, axis=1)
        return zd, standardize(Sb), Sb, zr

    def run(self, R, d_idx, d_z, configs: dict, batch: int = 256, R_rev=None, n_rev_rev: int = N_REVIEWS) -> dict:
        """configs: name -> ("lin", alpha, w, tau) or ("rrf",). Returns name -> (top-DEPTH indices, scores)."""
        n = d_idx.shape[0]
        out = {k: (np.empty((n, DEPTH), np.int32), np.empty((n, DEPTH), np.float32)) for k in configs}
        rows_r = np.arange(SAVE_DEPTH)
        for s in range(0, n, batch):
            e = min(n, s + batch)
            Rr = (R if R_rev is None else R_rev)[s * n_rev_rev:e * n_rev_rev]
            zd, zb, Sb, zr = self.components(R[s * N_REVIEWS:e * N_REVIEWS], d_idx[s:e], d_z[s:e], Rr, n_rev_rev)
            bm_top = None
            for name, cfg in configs.items():
                if cfg[0] == "rrf":
                    if bm_top is None:
                        bm_top = topk(Sb, DEPTH)[0]
                    F = np.zeros_like(zd)
                    r = np.arange(e - s)[:, None]
                    F[r, d_idx[s:e]] += 1.0 / (RRF_K + 1 + rows_r)
                    F[r, bm_top] += 1.0 / (RRF_K + 1 + np.arange(DEPTH))
                else:
                    _, alpha, w, tau = cfg
                    F = zd + alpha * zb
                    if w:
                        F[:, self.exp_idx] += w * np.maximum(zr - tau, 0.0)
                idx, sc = topk(F, DEPTH)
                out[name][0][s:e], out[name][1][s:e] = idx, sc
        return out


def write_tests(ws, args, tag, smoke, tests: dict, c2_table: dict) -> None:
    """Score the test queries with every config in `tests` and write submissions, results and top-100 candidates."""
    dt_idx, dt_z = load_dense(args.dense, "test", ws.test_qids, smoke)
    ft = Fuser(ws, item_review_docs(ws, lambda p: tuple(range(N_REVIEWS))))
    rest = ft.run(ws.R_test, dt_idx, dt_z, tests)
    ids = ws.corpus.item_ids
    for name, (idx, sc) in rest.items():
        preds = {q: [ids[j] for j in row[:TOP_K]] for q, row in zip(ws.test_qids, idx)}
        path = (SMOKE_DIR / "submissions" if smoke else SUBMISSION_DIR) / f"{name}.csv"
        write_submission(preds, [{"query_id": q} for q in ws.test_qids], set(ids), path)
        val_name = name.replace("_test", "")
        est = None
        if name.startswith("C2") and val_name in c2_table:
            est = {"mean_V1_V2s_recall@10": c2_table[val_name]["mean_recall@10"], "V1": f"{val_name}_V1", "V2s": f"{val_name}_V2s"}
        save_result(name, {"dense": args.dense, "fusion": tests[name], "split": "test", "lexical": BASE.as_dict()},
                    {"kaggle_public_recall@10": None}, smoke=smoke, submission=str(path.relative_to(ROOT)),
                    val_exp=val_name if name.startswith("C1") else None, val_estimate=est)
        np.savez_compressed((SMOKE_DIR if smoke else RESULTS_DIR) / "cands" / f"{name}.npz", query_ids=np.array(ws.test_qids),
                            item_idx=idx[:, :SAVE_DEPTH], scores=sc[:, :SAVE_DEPTH].astype(np.float16))


def main():
    set_seed(42)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dense", default="B3_ft_msmarco_listwise", help="experiment id whose results/cands/*.npz to fuse")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--test-only", action="store_true", help="skip validation; read alpha and the C2 table from the summary")
    ap.add_argument("--test-variants", default="", help="extra C2 test files as w:tau pairs, e.g. 0.2:4,0.3:5")
    args = ap.parse_args()
    extra = [tuple(float(x) for x in v.split(":")) for v in args.test_variants.split(",") if v]
    t0 = time.time()
    ws = Workspace(limit=args.limit, train_reviews=True)
    smoke = ws.smoke
    is_val, all5 = ws.train_is_val, tuple(range(N_REVIEWS))
    tag = args.dense.split("_")[0]  # e.g. "B3"
    ((SMOKE_DIR if smoke else RESULTS_DIR) / "cands").mkdir(parents=True, exist_ok=True)

    summary_path = (SMOKE_DIR if smoke else RESULTS_DIR) / f"C_{tag}_summary.json"
    if args.test_only:
        summ = json.loads(summary_path.read_text())
        best, alpha, c2_table = summ["best_c1"], summ["alpha"], summ["c2"]
        tests = {f"C2_test_{tag}_a{alpha:g}_w{w:g}_t{tau:g}": ("lin", alpha, w, tau) for w, tau in extra}
        write_tests(ws, args, tag, smoke, tests, c2_table)
        summ.setdefault("extra_test_submissions", [])
        summ["extra_test_submissions"] += [k for k in tests if k not in summ["extra_test_submissions"]]
        summary_path.write_text(json.dumps(summ, indent=1))
        print(f"wrote {list(tests)} ({time.time() - t0:.0f}s)")
        return

    # ---------------- validation (V1: only train-split items carry reviews)
    dv_idx, dv_z = load_dense(args.dense, "val", ws.val_qids, smoke)
    fv = Fuser(ws, item_review_docs(ws, lambda p: () if is_val[p] else all5))
    c1 = {f"C1_{tag}_alpha{a:g}": ("lin", a, 0.0, 0.0) for a in ALPHAS}
    c1[f"C1_{tag}_rrf"] = ("rrf",)
    res = fv.run(ws.R_val, dv_idx, dv_z, c1)
    table = {}
    for name, (idx, _) in res.items():
        ranks = gold_ranks(idx, ws.val_gold)
        m = summarize(ranks)
        table[name] = m
        save_result(name, {"dense": args.dense, "fusion": c1[name], "split": "val", "lexical": BASE.as_dict()}, m, smoke=smoke,
                    gold_rank=dict(zip(ws.val_qids, ranks.tolist())))
        print(f"[{name}] R@10={m['recall@10']:.4f} R@100={m['recall@100']:.4f} R@1000={m['recall@1000']:.4f}")
    lin = [k for k in c1 if c1[k][0] == "lin"]
    best = max(lin, key=lambda k: (table[k]["recall@10"], table[k]["recall@100"], -lin.index(k)))
    alpha = c1[best][1]
    print(f"== C1 best: {best} (alpha={alpha:g})")

    c2 = {f"C2_{tag}_a{alpha:g}_w{w:g}_t{tau:g}": ("lin", alpha, w, tau) for w, tau in REVIEW}
    c2[best] = c1[best]  # reference point (w = 0) evaluated under both scenarios
    val_pos = np.where(is_val)[0][:args.limit]
    scen = {
        "V1": (fv, None, N_REVIEWS),
        "V2s": (Fuser(ws, item_review_docs(ws, lambda p: V2_DOC_REVIEWS if is_val[p] else all5)),
                ws.R_train[review_rows(val_pos, V2_QUERY_REVIEWS)], len(V2_QUERY_REVIEWS)),
    }
    c2_table = {k: {} for k in c2}
    for sc_name, (fz, R_rev, nr) in scen.items():
        res2 = fz.run(ws.R_val, dv_idx, dv_z, c2, R_rev=R_rev, n_rev_rev=nr)
        for name, (idx, _) in res2.items():
            ranks = gold_ranks(idx, ws.val_gold)
            m = summarize(ranks)
            c2_table[name][sc_name] = m
            save_result(f"{name}_{sc_name}" if name != best else f"{name}_ref_{sc_name}",
                        {"dense": args.dense, "fusion": c2[name], "split": "val", "scenario": sc_name, "lexical": BASE.as_dict()},
                        m, smoke=smoke, gold_rank=dict(zip(ws.val_qids, ranks.tolist())))
    for name in c2:
        r = c2_table[name]
        r["mean_recall@10"] = round((r["V1"]["recall@10"] + r["V2s"]["recall@10"]) / 2, 4)
        print(f"[{name}] V1 R@10={r['V1']['recall@10']:.4f} V2* R@10={r['V2s']['recall@10']:.4f} mean={r['mean_recall@10']:.4f}")
    ranked_c2 = sorted((k for k in c2 if k != best), key=lambda k: -c2_table[k]["mean_recall@10"])
    print("== C2 ranking:", [(k, c2_table[k]["mean_recall@10"]) for k in ranked_c2[:5]], "| w=0:", c2_table[best]["mean_recall@10"])
    np.savez_compressed((SMOKE_DIR if smoke else RESULTS_DIR) / "cands" / f"{best}_val.npz", query_ids=np.array(ws.val_qids),
                        item_idx=res[best][0][:, :SAVE_DEPTH], scores=res[best][1][:, :SAVE_DEPTH].astype(np.float16))

    # ---------------- test (all 20k train items carry reviews)
    tests = {best.replace("C1_", "C1_test_"): ("lin", alpha, 0.0, 0.0)}
    for k in ranked_c2[:N_TEST_C2]:
        tests[k.replace("C2_", "C2_test_")] = c2[k]
    for w, tau in extra:
        tests[f"C2_test_{tag}_a{alpha:g}_w{w:g}_t{tau:g}"] = ("lin", alpha, w, tau)
    write_tests(ws, args, tag, smoke, tests, c2_table)

    out = summary_path
    out.write_text(json.dumps({"dense": args.dense, "best_c1": best, "alpha": alpha, "table": table, "c2": c2_table,
                               "c2_ranking": ranked_c2,
                               "test_submissions": list(tests), "total_runtime_sec": round(time.time() - t0, 1)}, indent=1))
    print(f"Saved {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
