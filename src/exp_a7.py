"""Experiment A7: expand each train item's document with its own train reviews (one variable on top of the A best).

Kaggle showed that many test gold items are train items (masking them dropped public R@10 0.487 -> 0.275),
and every train item comes with 5 reviews. Review-to-review matching may be much easier than review-to-catalog.

Validation cannot reproduce the test situation exactly (a val item's reviews are its query), so two scenarios:
  V1  gold has no expansion: query = 5 val reviews; only the 18k train-split items are expanded
  V2  gold has expansion:    query = val reviews 0-2; val items expanded with reviews 3-4, train-split items with all 5
Variants: none / concat (reviews appended to the document) / sum (meta BM25 + w * review BM25) /
zfuse (z_meta + w * max(0, z_rev - tau), z = per-query standardized score; z_rev only over expanded items),
which adds review evidence only when an item's review similarity stands out for that query.
Selection uses the mean of V1 and V2 Recall@10, i.e. it assumes about half of the test golds are train items
(a rough estimate from the masking A/B). Kaggle is the final judge.

Usage: python -m src.exp_a7 [--limit N]
"""
import argparse
import dataclasses
import json
import time

import numpy as np
import scipy.sparse as sp

from src.common import RESULTS_DIR, SMOKE_DIR, SUBMISSION_DIR, ROOT, TOP_K, save_result, set_seed, write_submission
from src.lexical import DEPTH, N_REVIEWS, LexConfig, LexicalRetriever, Workspace, _bm25_doc_weights, topk
from src.metrics import gold_ranks, summarize

# best configuration of experiment A (results/A_summary.json)
BASE = LexConfig(k1=3.0, b=1.0, query_mode="binary")
VARIANTS = {
    "none": dict(expansion="none"),
    "concat": dict(expansion="concat"),
    "sum_w0.5": dict(expansion="sum", expansion_weight=0.5),
    "sum_w1": dict(expansion="sum", expansion_weight=1.0),
    "sum_w2": dict(expansion="sum", expansion_weight=2.0),
}
ZFUSE = [(w, tau) for w in (0.5, 1.0, 2.0, 4.0) for tau in (2.0, 3.0, 4.0, 5.0)]
V2_QUERY_REVIEWS = (0, 1, 2)
V2_DOC_REVIEWS = (3, 4)


def item_review_docs(ws: Workspace, reviews_of) -> sp.csr_matrix:
    """(n_docs x V) counts: sum of the selected train reviews of each train item. reviews_of(pos) -> review indices."""
    rows, cols = [], []
    for p, item in enumerate(ws.train_item_idx):
        for j in reviews_of(p):
            rows.append(item)
            cols.append(N_REVIEWS * p + j)
    sel = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(ws.corpus.n_docs, ws.R_train.shape[0]))
    return (sel @ ws.R_train).tocsr()


def zfuse_search(ws: Workspace, docs: sp.csr_matrix, R: sp.csr_matrix, n_rev: int, combos: list,
                 k: int = DEPTH, batch: int = 256) -> dict:
    """Top-k indices for each (w, tau): z_meta + w * max(0, z_rev - tau)."""
    meta = LexicalRetriever(ws.corpus, BASE)
    WT_rev = sp.csr_matrix(_bm25_doc_weights(docs, BASE.k1, BASE.b).T, dtype=np.float32)
    expanded = np.diff(docs.indptr) > 0
    n = R.shape[0] // n_rev
    out = {c: np.empty((n, k), np.int32) for c in combos}
    for s in range(0, n, batch):
        e = min(n, s + batch)
        agg = sp.kron(sp.eye(e - s, format="csr"), np.ones((1, n_rev)), format="csr").astype(np.float32)
        Q = meta._weigh_queries((agg @ R[s * n_rev:e * n_rev]).tocsr())
        Sm = (Q @ meta.WT).toarray()
        Sr = (Q @ WT_rev).toarray()[:, expanded]
        zm = (Sm - Sm.mean(1, keepdims=True)) / (Sm.std(1, keepdims=True) + 1e-9)
        zr = (Sr - Sr.mean(1, keepdims=True)) / (Sr.std(1, keepdims=True) + 1e-9)
        for w, tau in combos:
            S = zm.copy()
            S[:, expanded] += w * np.maximum(zr - tau, 0.0)
            out[(w, tau)][s:e] = topk(S, k)[0]
    return out


def review_rows(positions, reviews) -> np.ndarray:
    return np.array([N_REVIEWS * p + j for p in positions for j in reviews])


def main():
    set_seed(42)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="first N val/test queries only (smoke test)")
    ap.add_argument("--n-test", type=int, default=2, help="write test CSVs for the top-N expansion variants")
    args = ap.parse_args()

    t0 = time.time()
    ws = Workspace(limit=args.limit, train_reviews=True)
    val_pos = np.where(ws.train_is_val)[0][:args.limit]
    gold = ws.train_item_idx[val_pos]
    assert (gold == ws.val_gold).all()
    is_val = ws.train_is_val
    all5 = tuple(range(N_REVIEWS))
    scenarios = {
        "V1": dict(R=ws.R_train[review_rows(val_pos, all5)], n_rev=N_REVIEWS,
                   docs=item_review_docs(ws, lambda p: () if is_val[p] else all5)),
        "V2": dict(R=ws.R_train[review_rows(val_pos, V2_QUERY_REVIEWS)], n_rev=len(V2_QUERY_REVIEWS),
                   docs=item_review_docs(ws, lambda p: V2_DOC_REVIEWS if is_val[p] else all5)),
    }
    print(f"[A7] review vocab ready, scenarios built ({time.time() - t0:.1f}s)")

    table = {}
    for name, kw in VARIANTS.items():
        cfg = dataclasses.replace(BASE, **kw)
        table[name] = {"config": cfg.as_dict()}
        for sc_name, sc in scenarios.items():
            t = time.time()
            ret = LexicalRetriever(ws.corpus, cfg, review_docs=sc["docs"])
            idx, _ = ret.search(sc["R"], n_rev=sc["n_rev"])["all"]
            ranks = gold_ranks(idx, gold)
            m = summarize(ranks)
            exp_id = f"A7_{sc_name}_{name}"
            save_result(exp_id, {**cfg.as_dict(), "split": "val", "scenario": sc_name,
                                 "query_reviews": list(V2_QUERY_REVIEWS) if sc_name == "V2" else list(all5)},
                        m, smoke=ws.smoke, runtime_sec=round(time.time() - t, 1),
                        gold_rank=dict(zip(ws.val_qids, ranks.tolist())))
            table[name][sc_name] = m
            print(f"[{exp_id}] R@10={m['recall@10']:.4f} R@100={m['recall@100']:.4f} ({time.time() - t:.1f}s)")
        table[name]["mean_recall@10"] = round((table[name]["V1"]["recall@10"] + table[name]["V2"]["recall@10"]) / 2, 4)

    zres = {sc_name: zfuse_search(ws, sc["docs"], sc["R"], sc["n_rev"], ZFUSE) for sc_name, sc in scenarios.items()}
    for w, tau in ZFUSE:
        name = f"zfuse_w{w:g}_t{tau:g}"
        cfg = {**BASE.as_dict(), "expansion": "zfuse", "zfuse_w": w, "zfuse_tau": tau}
        table[name] = {"config": cfg}
        for sc_name in scenarios:
            ranks = gold_ranks(zres[sc_name][(w, tau)], gold)
            m = summarize(ranks)
            save_result(f"A7_{sc_name}_{name}", {**cfg, "split": "val", "scenario": sc_name}, m, smoke=ws.smoke,
                        gold_rank=dict(zip(ws.val_qids, ranks.tolist())))
            table[name][sc_name] = m
        table[name]["mean_recall@10"] = round((table[name]["V1"]["recall@10"] + table[name]["V2"]["recall@10"]) / 2, 4)
        print(f"[A7_{name}] V1 R@10={table[name]['V1']['recall@10']:.4f} V2 R@10={table[name]['V2']['recall@10']:.4f}")

    ranked = sorted((n for n in table if n != "none"), key=lambda n: -table[n]["mean_recall@10"])
    print("== A7 ranking by mean(V1, V2) R@10:", [(n, table[n]["mean_recall@10"]) for n in ranked],
          "| none:", table["none"]["mean_recall@10"])

    # test CSVs for the top variants (expansion with all 5 reviews of all 20k train items)
    test_docs = item_review_docs(ws, lambda p: all5)
    for name in ranked[:args.n_test]:
        t = time.time()
        if name.startswith("zfuse"):
            c = (table[name]["config"]["zfuse_w"], table[name]["config"]["zfuse_tau"])
            idx = zfuse_search(ws, test_docs, ws.R_test, N_REVIEWS, [c])[c]
            cfg_dict = table[name]["config"]
        else:
            cfg = dataclasses.replace(BASE, **VARIANTS[name])
            idx, _ = LexicalRetriever(ws.corpus, cfg, review_docs=test_docs).search(ws.R_test)["all"]
            cfg_dict = cfg.as_dict()
        exp_id = f"A7_test_{name}"
        ids = ws.corpus.item_ids
        preds = {q: [ids[j] for j in row[:TOP_K]] for q, row in zip(ws.test_qids, idx)}
        path = (SMOKE_DIR / "submissions" if ws.smoke else SUBMISSION_DIR) / f"{exp_id}.csv"
        write_submission(preds, [{"query_id": q} for q in ws.test_qids], set(ids), path)
        save_result(exp_id, {**cfg_dict, "split": "test"}, {"kaggle_public_recall@10": None}, smoke=ws.smoke,
                    runtime_sec=round(time.time() - t, 1), submission=str(path.relative_to(ROOT)))

    out = (SMOKE_DIR if ws.smoke else RESULTS_DIR) / "A7_summary.json"
    out.write_text(json.dumps({"base": BASE.as_dict(), "ranking": ranked, "table": table, "limit": args.limit,
                               "total_runtime_sec": round(time.time() - t0, 1)}, indent=1))
    print(f"Saved {out} (total {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
