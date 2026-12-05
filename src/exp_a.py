"""Experiment A: lexical baselines. Each stage changes one variable from the best validation config so far.

  A1  TF-IDF cosine, all fields
  A2  BM25 (k1=1.2, b=0.75), all fields                         [model]
  A3  field sets (concat), then per-field score sum on the best set  [fields]
  A4  k1 x b grid (3 x 3); if the grid optimum has k1=2.0 and/or b=0.9,
      add k1=3.0 and/or b=1.0 (one step, upper side only)        [BM25 parameters]
  A5  query modes: binary / per-review max-norm / per-review RRF [how the 5 reviews are used]
  A6  best config with train items masked from the candidates    [train masking]
  test  best BM25 config, masked and unmasked; TF-IDF (A1) unmasked

Selection key: validation Recall@10, then Recall@100; ties keep the earlier (simpler) config.
Usage: python -m src.exp_a [--limit N] [--dry-run]
"""
import argparse
import dataclasses
import json
import time

from src.common import RESULTS_DIR, SMOKE_DIR, set_seed
from src.lexical import LexConfig, Workspace, run_test, run_val

K1_GRID = (0.6, 1.2, 2.0)
B_GRID = (0.3, 0.6, 0.9)
K1_EXT, B_EXT = 3.0, 1.0  # one-step extension when the grid optimum is on the upper boundary
FIELD_SETS = {
    "title": ("title",),
    "title_store": ("title", "store"),
    "title_store_features": ("title", "store", "features"),
}
QUERY_MODES = ("binary", "per_review_norm", "per_review_rrf")
N_VAL_RUNS = 1 + 1 + len(FIELD_SETS) + 2 + len(K1_GRID) * len(B_GRID) + len(QUERY_MODES) + 2


def better(a: dict, b: dict) -> bool:
    return (a["recall@10"], a["recall@100"]) > (b["recall@10"], b["recall@100"])


def main():
    set_seed(42)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="first N val/test queries only (smoke test, no CSV)")
    ap.add_argument("--dry-run", action="store_true", help="print the run plan and exit")
    args = ap.parse_args()
    if args.dry_run:
        print(f"{N_VAL_RUNS} validation runs (+ up to 7 grid-extension runs) + 2 test scoring passes (3 submission CSVs)")
        return

    t0 = time.time()
    ws = Workspace(limit=args.limit)
    log = []

    def run(stage, exp_id, cfg, mask=False, save_cands=False):
        m = run_val(ws, cfg, exp_id, mask_train=mask, save_cands=save_cands)
        log.append({"stage": stage, "exp_id": exp_id, "config": cfg.as_dict(), "mask_train": mask, "metrics": m})
        return m

    def pick(stage, candidates):
        """candidates: list of (exp_id, cfg, metrics); returns the best (exp_id, cfg, metrics)."""
        best = candidates[0]
        for c in candidates[1:]:
            if better(c[2], best[2]):
                best = c
        log.append({"stage": stage, "selected": best[0]})
        print(f"== {stage}: selected {best[0]} (R@10={best[2]['recall@10']:.4f})")
        return best

    # A1, A2
    tfidf = LexConfig(model="tfidf")
    run("A1", "A1_tfidf_all", tfidf)
    cfg = LexConfig()
    best = ("A2_bm25_all", cfg, run("A2", "A2_bm25_all", cfg))

    # A3: field sets, then per-field sum on the best set
    cands = [best]
    for name, fields in FIELD_SETS.items():
        c = dataclasses.replace(best[1], fields=fields)
        cands.append((f"A3_fields_{name}", c, run("A3", f"A3_fields_{name}", c)))
    best = pick("A3a", cands)
    fields = best[1].fields
    cands = [best]
    for name, weights in (("equal", None), ("title2", tuple(2.0 if f == "title" else 1.0 for f in fields))):
        c = dataclasses.replace(best[1], field_mode="sum", field_weights=weights)
        cands.append((f"A3_sum_{name}", c, run("A3", f"A3_sum_{name}", c)))
    best = pick("A3b", cands)

    # A4: k1 x b, then one extension step if the best grid cell sits on the upper boundary
    base = best
    cands = [best]
    grid = []
    for k1 in K1_GRID:
        for b in B_GRID:
            c = dataclasses.replace(base[1], k1=k1, b=b)
            grid.append((f"A4_k1_{k1}_b_{b}", c, run("A4", f"A4_k1_{k1}_b_{b}", c)))
    cands += grid
    best = pick("A4", cands)
    grid_best = pick("A4_grid_only", grid)[1]
    k1s, bs = list(K1_GRID), list(B_GRID)
    if grid_best.k1 == K1_GRID[-1]:
        k1s.append(K1_EXT)
    if grid_best.b == B_GRID[-1]:
        bs.append(B_EXT)
    ext = [(k1, b) for k1 in k1s for b in bs if k1 not in K1_GRID or b not in B_GRID]
    if ext:
        for k1, b in ext:
            c = dataclasses.replace(base[1], k1=k1, b=b)
            cands.append((f"A4ext_k1_{k1}_b_{b}", c, run("A4ext", f"A4ext_k1_{k1}_b_{b}", c)))
        best = pick("A4ext", cands)

    # A5: query modes
    cands = [best]
    for mode in QUERY_MODES:
        c = dataclasses.replace(best[1], query_mode=mode)
        cands.append((f"A5_query_{mode}", c, run("A5", f"A5_query_{mode}", c)))
    best = pick("A5", cands)

    # A6: masking on validation (save candidates of the final config for later fusion)
    run("A6", "A6_best_nomask", best[1], mask=False, save_cands=True)
    run("A6", "A6_best_mask", best[1], mask=True, save_cands=True)

    # test submissions
    run_test(ws, best[1], {"nomask": "A_test_bm25_nomask", "mask": "A_test_bm25_mask"}, save_cands=True,
             val_exps={"nomask": "A6_best_nomask", "mask": "A6_best_mask"})
    run_test(ws, tfidf, {"nomask": "A_test_tfidf_nomask"}, val_exps={"nomask": "A1_tfidf_all"})

    summary = {"best_config": best[1].as_dict(), "best_from": best[0], "limit": args.limit,
               "total_runtime_sec": round(time.time() - t0, 1), "runs": log}
    out = (SMOKE_DIR if ws.smoke else RESULTS_DIR) / "A_summary.json"
    out.write_text(json.dumps(summary, indent=1))
    print(f"Saved {out} (total {summary['total_runtime_sec']}s)")


if __name__ == "__main__":
    main()
