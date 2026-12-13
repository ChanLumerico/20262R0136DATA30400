"""Val check of the M6 hypothesis (note 32a): does showing the cross-encoder more of the item text help?

Compares M5 (review budget 320) and M6 (224) on the 2,000 val queries whose gold is in the top-100, grouped by the
share of the gold item text each budget lets the cross-encoder see and by review length, and reports what adding M6
to the M4 + M5 stack changes (2-fold, same folds as src.stack). Prints and stores aggregates only (counts, R@10,
correlations); no review text is printed.

Usage:
  python -m src.diag_item_view        -> results/M6_diag.json
"""
import json
from math import comb

import numpy as np

from src.common import RESULTS_DIR, load_all, set_seed
from src.metrics import gold_ranks
from src.stack import VAL_FIRST, cross_fit
from src.transductive import rerank, val_cands

CES = ("M4k100_ce", "M5k100_ce", "M6_ce")


def sign_test(a, b):
    up, dn = int((a & ~b).sum()), int((~a & b).sum())
    n = up + dn
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(up, dn) + 1)) / 2 ** n) if n else 1.0
    return {"only_first": up, "only_second": dn, "p_two_sided": round(p, 4)}


def main():
    set_seed(42)
    from transformers import AutoTokenizer
    from src.rerank import Pieces
    catalog, train, _, _ = load_all()
    by_id = {q["query_id"]: q for q in train}
    vi, vs, vg = val_cands(VAL_FIRST)
    I, S = vi[:, :100], vs[:, :100].astype(np.float64)
    ds = {c: np.load(RESULTS_DIR / "cands" / f"{c}_val.npz") for c in CES}
    qids = ds[CES[0]]["query_ids"].tolist()
    for c, d in ds.items():
        assert (d["item_idx"] == I).all() and d["query_ids"].tolist() == qids, c
    L = {c: d["ce"].astype(np.float64) for c, d in ds.items()}
    r = gold_ranks(I, vg)
    inl = r >= 0

    def hit(score):
        g = gold_ranks(rerank(I, score), vg)
        return (g >= 0) & (g < 10)
    h = {"first": inl & (r < 10), **{c: hit(L[c]) for c in CES},
         "stack_without": hit(cross_fit(S, [L["M4k100_ce"], L["M5k100_ce"]], r)[0]),
         "stack_with": hit(cross_fit(S, [L[c] for c in CES], r)[0])}

    tok = AutoTokenizer.from_pretrained("bert-base-uncased")   # same word pieces as bert-large-uncased
    seen = {}
    for qb in (320, 224):
        P = Pieces(tok, 512, qb)
        P.add_queries([by_id[q] for q in qids])
        P.add_items(catalog, vg)
        seen[qb] = np.array([min(1.0, (509 - len(P.Q[q])) / max(1, len(P.D[int(g)]))) for q, g in zip(qids, vg)])
    P0 = Pieces(tok, 10 ** 6, 10 ** 6)
    P0.add_queries([by_id[q] for q in qids])
    qlen = np.array([len(P0.Q[q]) for q in qids])

    def row(m):
        m = m & inl
        out = {"n": int(m.sum())}
        out.update({k: round(float(h[k][m].mean()), 4) for k in ("first", "M5k100_ce", "M6_ce", "stack_without", "stack_with")})
        out["M6_minus_M5"] = round(out["M6_ce"] - out["M5k100_ce"], 4)
        out["stack_gain"] = round(out["stack_with"] - out["stack_without"], 4)
        out["gold_fully_seen_320"] = round(float((seen[320][m] >= 1).mean()), 3)
        out["gold_fully_seen_224"] = round(float((seen[224][m] >= 1).mean()), 3)
        return out
    x = seen[320]
    by_seen = {"all": row(x >= 1), "75-100%": row((x >= .75) & (x < 1)), "50-75%": row((x >= .5) & (x < .75)), "<50%": row(x < .5)}
    by_group = {"fully seen at both budgets": row((seen[320] >= 1) & (seen[224] >= 1)),
                "newly fully seen at 224": row((seen[320] < 1) & (seen[224] >= 1)),
                "still cut at 224": row(seen[224] < 1)}
    by_review = {f"{lo}-{hi if hi < 10 ** 9 else ''}": row((qlen >= lo) & (qlen < hi))
                 for lo, hi in ((0, 224), (224, 320), (320, 480), (480, 800), (800, 10 ** 9))}

    def zc(a):
        return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)
    corr = {f"{a}~{b}": {"within_query_logit_corr": round(float((zc(L[a]) * zc(L[b])).mean()), 3),
                         "top10_hit_disagreement": round(float((h[a] != h[b]).mean()), 3)}
            for a, b in (("M4k100_ce", "M5k100_ce"), ("M5k100_ce", "M6_ce"), ("M4k100_ce", "M6_ce"))}
    out = {"r@10": {k: round(float(v.mean()), 4) for k, v in h.items()},
           "gold_fully_seen": {"320": round(float((seen[320] >= 1).mean()), 3), "224": round(float((seen[224] >= 1).mean()), 3)},
           "by_gold_seen_at_320": by_seen, "by_group": by_group, "by_review_wordpieces": by_review,
           "stack_with_vs_without": sign_test(h["stack_with"], h["stack_without"]),
           "M6_vs_M5_alone": sign_test(h["M6_ce"], h["M5k100_ce"]), "diversity": corr}
    path = RESULTS_DIR / "M6_diag.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
