"""Experiment C3: add the dense review route (DR, src.dense_review) to the best C2 fusion.

fused = z_d + alpha * z_b + w_r * max(0, z_r - tau_r) + w_dr * max(0, z_dr - tau_dr)
  z_d, z_b, z_r  as in src.fusion (dense B3, BM25, lexical review route)
  z_dr           DR similarity, standardized per query over all review documents (mean/std saved on AWS). Only the
                 DR top-100 are known; every other train item gets no DR bonus. The 100th z is about 3.0 at the
                 median, below every tau_dr in the grid, so the cut-off changes almost nothing.
Base (alpha, w_r, tau_r) = (0.2, 0.3, 4): the C2 setting with the best Kaggle score (note 09). Every C3 run changes
only the DR term relative to it, plus runs where DR replaces the lexical route (w_r = 0).

Validation scenarios are the same as C2 (V1: val golds carry no review document; V2*: val golds carry reviews 3-4,
the review routes query with reviews 0-2). Stage 1 picks the DR similarity (dot / cos) by DR-alone Recall@10 on V2*
(results/DR_<dense>.json). Stage 2 runs the grid below.

Selection rules, fixed before the grid was run (C2 showed that mean(V1, V2*) is too conservative for Kaggle, while
the most aggressive setting with V1 far below the base lost on Kaggle):
  primary       max V2* Recall@10 among runs with w_dr > 0 and V1 >= V1(base) - V1_SLACK (ties: higher V1)
  conservative  max mean(V1, V2*) among runs with w_dr > 0
Test files: both selections with B3 (dense and DR from B3), and the primary one with B3all (dense and DR from the
encoder trained on all 20k train queries; same hyperparameters, no validation possible).
Usage: python -m src.fusion_c3 [--limit N]
"""
import argparse
import json
import time

import numpy as np

from src.common import RESULTS_DIR, ROOT, SMOKE_DIR, SUBMISSION_DIR, TOP_K, save_result, set_seed, write_submission
from src.exp_a7 import BASE, V2_DOC_REVIEWS, V2_QUERY_REVIEWS, item_review_docs, review_rows
from src.fusion import DEPTH, SAVE_DEPTH, Fuser, load_dense
from src.lexical import N_REVIEWS, Workspace, topk
from src.metrics import gold_ranks, summarize

DENSE, DENSE_ALL = "B3_ft_msmarco_listwise", "B3all_ft_msmarco_listwise"
ALPHA, W_R, TAU_R = 0.2, 0.3, 4.0
W_DR = (0.1, 0.2, 0.3, 0.5)
TAU_DR = (4.0, 4.5, 5.0)
REPLACE_W_DR = (0.2, 0.3, 0.5, 0.75, 1.0, 1.5)  # DR instead of the lexical route, tau_dr = 4
V1_SLACK = 0.015
# The first run had REPLACE_W_DR = (0.2, 0.3, 0.5); its primary selection sat on that boundary (w_dr = 0.5), so the
# grid was extended in that direction (same practice as A4ext). The first run's selections are kept in the summary.
FIRST_RUN = {"replace_w_dr": [0.2, 0.3, 0.5], "primary": "C3_B3_cos_r0t0_d0.5t4", "conservative": "C3_B3_cos_r0t0_d0.2t4"}


def cfg_name(tag: str, sim: str, cfg: tuple) -> str:
    _, w_r, tau_r, w_dr, tau_dr = cfg
    return f"C3_{tag}_{sim}_r{w_r:g}t{tau_r:g}_d{w_dr:g}t{tau_dr:g}"


def run(fz: Fuser, R, d_idx, d_z, dr_idx, dr_z, configs: dict, R_rev=None, n_rev_rev: int = N_REVIEWS, batch: int = 256) -> dict:
    """configs: name -> (alpha, w_r, tau_r, w_dr, tau_dr). Returns name -> (top-DEPTH indices, scores)."""
    n = d_idx.shape[0]
    out = {k: (np.empty((n, DEPTH), np.int32), np.empty((n, DEPTH), np.float32)) for k in configs}
    for s in range(0, n, batch):
        e = min(n, s + batch)
        Rr = (R if R_rev is None else R_rev)[s * n_rev_rev:e * n_rev_rev]
        zd, zb, _, zr = fz.components(R[s * N_REVIEWS:e * N_REVIEWS], d_idx[s:e], d_z[s:e], Rr, n_rev_rev)
        rows = np.arange(e - s)[:, None]
        for name, (alpha, w_r, tau_r, w_dr, tau_dr) in configs.items():
            F = zd + alpha * zb
            if w_r:
                F[:, fz.exp_idx] += w_r * np.maximum(zr - tau_r, 0.0)
            if w_dr:  # each row of dr_idx holds distinct items (one review document per train item)
                F[rows, dr_idx[s:e]] += w_dr * np.maximum(dr_z[s:e] - tau_dr, 0.0)
            idx, sc = topk(F, DEPTH)
            out[name][0][s:e], out[name][1][s:e] = idx, sc
    return out


def choose_sim(smoke: bool) -> tuple:
    d = json.loads(((SMOKE_DIR if smoke and not (RESULTS_DIR / f"DR_{DENSE}.json").exists() else RESULTS_DIR) / f"DR_{DENSE}.json").read_text())
    m = d["metrics"]
    sims = [k.split("_")[1] for k in m if k.startswith("V2s_")]
    best = max(sims, key=lambda s: (m[f"V2s_{s}"]["recall@10"], m[f"V2s_{s}"]["recall@100"]))
    return best, {s: m[f"V2s_{s}"] for s in sims}


def main():
    set_seed(42)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    t0 = time.time()
    ws = Workspace(limit=args.limit, train_reviews=True)
    smoke = ws.smoke
    out_dir = SMOKE_DIR if smoke else RESULTS_DIR
    (out_dir / "cands").mkdir(parents=True, exist_ok=True)
    is_val, all5 = ws.train_is_val, tuple(range(N_REVIEWS))
    tag = DENSE.split("_")[0]

    sim, sim_table = choose_sim(smoke)
    print(f"== stage 1: DR similarity = {sim} ({ {s: v['recall@10'] for s, v in sim_table.items()} })")

    base = (ALPHA, W_R, TAU_R, 0.0, 0.0)
    configs = {f"C3_{tag}_base_r{W_R:g}t{TAU_R:g}": base}
    for w in W_DR:
        for t in TAU_DR:
            c = (ALPHA, W_R, TAU_R, w, t)
            configs[cfg_name(tag, sim, c)] = c
    for w in REPLACE_W_DR:
        c = (ALPHA, 0.0, 0.0, w, 4.0)
        configs[cfg_name(tag, sim, c)] = c
    base_name = next(iter(configs))

    dv_idx, dv_z = load_dense(DENSE, "val", ws.val_qids, smoke)
    val_pos = np.where(is_val)[0][:args.limit]
    scen = {
        "V1": (Fuser(ws, item_review_docs(ws, lambda p: () if is_val[p] else all5)), None, N_REVIEWS),
        "V2s": (Fuser(ws, item_review_docs(ws, lambda p: V2_DOC_REVIEWS if is_val[p] else all5)),
                ws.R_train[review_rows(val_pos, V2_QUERY_REVIEWS)], len(V2_QUERY_REVIEWS)),
    }
    table = {k: {} for k in configs}
    for sc_name, (fz, R_rev, nr) in scen.items():
        dr_idx, dr_z = load_dense(f"DR_{DENSE}_{sim}", sc_name, ws.val_qids, smoke)
        res = run(fz, ws.R_val, dv_idx, dv_z, dr_idx, dr_z, configs, R_rev=R_rev, n_rev_rev=nr)
        for name, (idx, _) in res.items():
            ranks = gold_ranks(idx, ws.val_gold)
            m = summarize(ranks)
            table[name][sc_name] = m
            a, w_r, tau_r, w_dr, tau_dr = configs[name]
            save_result(f"{name}_{sc_name}", {"dense": DENSE, "dense_review": f"DR_{DENSE}", "sim": sim, "split": "val",
                                              "scenario": sc_name, "lexical": BASE.as_dict(),
                                              "fusion": {"alpha": a, "w_r": w_r, "tau_r": tau_r, "w_dr": w_dr, "tau_dr": tau_dr}},
                        m, smoke=smoke, gold_rank=dict(zip(ws.val_qids, ranks.tolist())))
        print(f"[{sc_name}] done ({time.time() - t0:.0f}s)")
    for name, r in table.items():
        r["mean_recall@10"] = round((r["V1"]["recall@10"] + r["V2s"]["recall@10"]) / 2, 4)
        print(f"[{name}] V1 R@10={r['V1']['recall@10']:.4f} V2* R@10={r['V2s']['recall@10']:.4f} mean={r['mean_recall@10']:.4f}")

    # ---------------- selection (rules fixed in the module docstring)
    v1_base = table[base_name]["V1"]["recall@10"]
    with_dr = [k for k in configs if configs[k][3] > 0]
    ok = [k for k in with_dr if table[k]["V1"]["recall@10"] >= v1_base - V1_SLACK - 1e-9]
    primary = max(ok, key=lambda k: (table[k]["V2s"]["recall@10"], table[k]["V1"]["recall@10"])) if ok else None
    conservative = max(with_dr, key=lambda k: (table[k]["mean_recall@10"], table[k]["V2s"]["recall@10"]))
    print(f"== primary: {primary} | conservative: {conservative}")

    # ---------------- test files
    tests = []  # (test name, val name, dense exp, config)
    for sel in dict.fromkeys(x for x in (primary, conservative) if x):
        tests.append((sel.replace("C3_", "C3_test_"), sel, DENSE, configs[sel]))
    if primary:
        tag_all = DENSE_ALL.split("_")[0]
        tests.append((primary.replace("C3_", "C3_test_").replace(f"_{tag}_", f"_{tag_all}_"), primary, DENSE_ALL, configs[primary]))
    ft = Fuser(ws, item_review_docs(ws, lambda p: all5))
    ids = ws.corpus.item_ids
    for test_name, val_name, dense, cfg in tests:
        dt_idx, dt_z = load_dense(dense, "test", ws.test_qids, smoke)
        drt_idx, drt_z = load_dense(f"DR_{dense}_{sim}", "test", ws.test_qids, smoke)
        idx, sc = run(ft, ws.R_test, dt_idx, dt_z, drt_idx, drt_z, {test_name: cfg})[test_name]
        preds = {q: [ids[j] for j in row[:TOP_K]] for q, row in zip(ws.test_qids, idx)}
        path = (SMOKE_DIR / "submissions" if smoke else SUBMISSION_DIR) / f"{test_name}.csv"
        write_submission(preds, [{"query_id": q} for q in ws.test_qids], set(ids), path)
        a, w_r, tau_r, w_dr, tau_dr = cfg
        est = {"mean_V1_V2s_recall@10": table[val_name]["mean_recall@10"], "V1": f"{val_name}_V1", "V2s": f"{val_name}_V2s",
               "validated_with": DENSE}
        save_result(test_name, {"dense": dense, "dense_review": f"DR_{dense}", "sim": sim, "split": "test", "lexical": BASE.as_dict(),
                                "fusion": {"alpha": a, "w_r": w_r, "tau_r": tau_r, "w_dr": w_dr, "tau_dr": tau_dr}},
                    {"kaggle_public_recall@10": None}, smoke=smoke, submission=str(path.relative_to(ROOT)), val_estimate=est)
        np.savez_compressed(out_dir / "cands" / f"{test_name}.npz", query_ids=np.array(ws.test_qids),
                            item_idx=idx[:, :SAVE_DEPTH], scores=sc[:, :SAVE_DEPTH].astype(np.float16))

    summary = {"dense": DENSE, "dense_all": DENSE_ALL, "sim": sim, "sim_stage1": sim_table, "base": base_name,
               "base_fusion": {"alpha": ALPHA, "w_r": W_R, "tau_r": TAU_R}, "v1_slack": V1_SLACK, "first_run": FIRST_RUN, "table": table,
               "primary": primary, "conservative": conservative, "test_submissions": [t[0] for t in tests],
               "total_runtime_sec": round(time.time() - t0, 1)}
    path = out_dir / f"C3_{tag}_summary.json"
    path.write_text(json.dumps(summary, indent=1))
    print(f"Saved {path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
