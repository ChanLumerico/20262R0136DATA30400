"""Candidate success and failure cases for the report (val queries; ids, ranks, lengths and catalog titles only).

No review text is read into the output: queries are described by their review word count and ids. The cases are
candidates; the reviews of the cases that go into the report are chosen by hand.
Ranks are out-of-fold: the stack is the 2-fold cross-fitted learning-to-rank score of src.stack (no T1, whose effect
depends on the pool size and cannot be judged on 2,000 val queries).
Categories (rank 1 = top; "first" = the first-stage fused score, C1 top-100):
  rescued        first stage puts the gold at rank 11 or lower, the stack at rank 1
  demoted        first stage has the gold in its top-10, the stack pushes it out of the top-10
  not_retrieved  the gold is not in the first-stage top-100 (no re-ranker can recover it)
  near_duplicate the stack's rank-1 item is not the gold but has the same store and a similar title (word Jaccard >= 0.5)
  item_cut       gold in the top-100, the stack misses the top-10, and the cross-encoder saw less than half of the gold text
Usage: python -m src.cases                                   (cross-encoders of the final submission)
       python -m src.cases --ce M4k100_ce,M5k100_ce,M6k100_ce
-> results/case_candidates.json, report/case_candidates.md
"""
import argparse
import json
import re

import numpy as np

from src.common import RESULTS_DIR, ROOT, load_all, set_seed
from src.dense import doc_text, review_texts
from src.metrics import gold_ranks
from src.stack import VAL_FIRST, cross_fit
from src.transductive import rerank, val_cands

CATEGORIES = ("rescued", "demoted", "not_retrieved", "near_duplicate", "item_cut")


def words(s: str) -> set:
    return set(re.findall(r"[a-z0-9]+", (s or "").lower()))


def jaccard(a: str, b: str) -> float:
    A, B = words(a), words(b)
    return len(A & B) / max(1, len(A | B))


def cell(title: str) -> str:
    """A catalog title shortened for a markdown table cell."""
    return (title or "")[:60].replace("|", "/")


def top_category(path) -> str:
    if isinstance(path, list):
        return str(path[0]) if path else ""
    return str(path or "").split(">")[0].split("|")[0].strip()


def main():
    set_seed(42)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ce", default="M4k100_ce,M5k100_ce", help="cross-encoders of the stack (results/cands/<ce>_val.npz)")
    ap.add_argument("--query-budget", type=int, default=320, help="review budget of the cross-encoders, for the share of the gold text seen")
    ap.add_argument("--per", type=int, default=6, help="examples per category")
    args = ap.parse_args()
    ces = args.ce.split(",")

    catalog, train, _, _ = load_all()
    by_id = {q["query_id"]: q for q in train}
    cat_of = {q["item_id"]: top_category(q.get("category_path")) for q in train}
    vi, vs, vg = val_cands(VAL_FIRST)
    I, S = vi[:, :100], vs[:, :100].astype(np.float64)
    ds = [np.load(RESULTS_DIR / "cands" / f"{c}_val.npz") for c in ces]
    qids = ds[0]["query_ids"].tolist()
    for c, d in zip(ces, ds):
        assert (d["item_idx"] == I).all(), f"{c} val list differs from {VAL_FIRST}"
    Cs = [d["ce"].astype(np.float64) for d in ds]
    r = gold_ranks(I, vg)
    stack, _ = cross_fit(S, Cs, r)
    ranks = {"first": r, **{c: gold_ranks(rerank(I, C), vg) for c, C in zip(ces, Cs)}, "stack": gold_ranks(rerank(I, stack), vg)}
    top1 = rerank(I, stack)[:, 0]

    # share of the gold item text that the cross-encoder sees (same truncation as src.rerank.Pieces)
    from transformers import AutoTokenizer
    from src.rerank import Pieces
    P = Pieces(AutoTokenizer.from_pretrained("bert-base-uncased"), 512, args.query_budget)
    P.add_queries([by_id[q] for q in qids])
    P.add_items(catalog, vg)
    seen = np.array([min(1.0, (509 - len(P.Q[q])) / max(1, len(P.D[int(g)]))) for q, g in zip(qids, vg)])
    review_words = np.array([sum(len(t.split()) for t in review_texts(by_id[q])) for q in qids])

    rows = []
    for k, q in enumerate(qids):
        g, t = int(vg[k]), int(top1[k])
        gi, ti = catalog[g], catalog[t]
        rows.append({
            "query_id": q, "gold_item": gi["item_id"], "gold_title": gi.get("title") or "", "gold_store": gi.get("store") or "",
            "gold_category": cat_of.get(gi["item_id"], ""), "gold_words": len(doc_text(gi).split()),
            "gold_seen_by_ce": round(float(seen[k]), 3), "review_words": int(review_words[k]),
            "rank": {n: (int(v[k]) + 1 if v[k] >= 0 else None) for n, v in ranks.items()},
            "top1_item": ti["item_id"], "top1_title": ti.get("title") or "", "top1_category": cat_of.get(ti["item_id"]),
            "top1_same_store": t != g and (ti.get("store") or "") == (gi.get("store") or "") != "",
            "top1_title_jaccard": round(jaccard(ti.get("title"), gi.get("title")), 3) if t != g else 1.0})

    def rk(x, n):
        return x["rank"][n] if x["rank"][n] is not None else 999
    member = {
        "rescued": lambda x: rk(x, "first") >= 11 and rk(x, "stack") == 1,
        "demoted": lambda x: rk(x, "first") <= 10 and rk(x, "stack") > 10,
        "not_retrieved": lambda x: x["rank"]["first"] is None,
        "near_duplicate": lambda x: rk(x, "stack") > 1 and x["top1_same_store"] and x["top1_title_jaccard"] >= 0.5,
        "item_cut": lambda x: x["rank"]["first"] is not None and rk(x, "stack") > 10 and x["gold_seen_by_ce"] < 0.5}
    order = {  # which members are shown first (deterministic)
        "rescued": lambda x: -rk(x, "first"), "demoted": lambda x: (rk(x, "first"), -rk(x, "stack")),
        "not_retrieved": lambda x: x["query_id"], "near_duplicate": lambda x: -x["top1_title_jaccard"],
        "item_cut": lambda x: x["gold_seen_by_ce"]}
    out = {"config": {"cross_encoders": ces, "val_first_stage": VAL_FIRST, "query_budget": args.query_budget, "n_queries": len(qids)},
           "counts": {}, "cases": {}}
    for c in CATEGORIES:
        m = [x for x in rows if member[c](x)]
        out["counts"][c] = len(m)
        out["cases"][c] = sorted(m, key=order[c])[:args.per]
    misses = [x for x in rows if rk(x, "stack") > 1]
    out["counts"]["stack_rank1_wrong"] = len(misses)
    known = [x for x in misses if x["top1_category"] is not None and x["gold_category"]]
    out["counts"]["wrong_top1_same_category_share"] = round(float(np.mean([x["top1_category"] == x["gold_category"] for x in known])), 3) if known else None
    out["counts"]["wrong_top1_same_category_n"] = len(known)
    (RESULTS_DIR / "case_candidates.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    def fmt_rank(v):
        return ">100" if v is None else str(v)
    names = ["first"] + ces + ["stack"]
    md = ["# Case candidates (val, out-of-fold ranks)", "",
          f"Stack: first-stage score + {', '.join(ces)} (2-fold). Generated by `python -m src.cases --ce {args.ce}`. "
          "Queries are described by ids and numbers only; the reviews are not shown here.", "",
          "| category | val queries |", "|---|---|"]
    md += [f"| {c} | {out['counts'][c]} |" for c in CATEGORIES]
    md += [f"| stack rank 1 wrong | {out['counts']['stack_rank1_wrong']} |",
           f"| wrong rank-1 item in the gold's top category (where known) | {out['counts']['wrong_top1_same_category_share']} of {out['counts']['wrong_top1_same_category_n']} |", ""]
    for c in CATEGORIES:
        md += [f"## {c}", "", "| query | gold item | gold title | gold category | ranks (" + " / ".join(names) + ") | review words | gold seen | stack rank-1 item | its title | same store | title Jaccard |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for x in out["cases"][c]:
            md.append(f"| {x['query_id']} | {x['gold_item']} | {cell(x['gold_title'])} | {x['gold_category']} | "
                      f"{' / '.join(fmt_rank(x['rank'][n]) for n in names)} | {x['review_words']} | {x['gold_seen_by_ce']:.0%} | "
                      f"{x['top1_item']} | {cell(x['top1_title'])} | {'yes' if x['top1_same_store'] else ''} | {x['top1_title_jaccard']} |")
        md.append("")
    (ROOT / "report" / "case_candidates.md").write_text("\n".join(md) + "\n")
    print(json.dumps(out["counts"]))


if __name__ == "__main__":
    main()
