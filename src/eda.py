"""Exploratory data analysis: structure, field coverage, lengths, train/test/catalog overlap, categories."""
import collections
import json
import re
import statistics as st

from src.common import load_all, ROOT, set_seed


def pct(xs, ps=(50, 90, 99)):
    xs = sorted(xs)
    return {f"p{p}": xs[min(len(xs) - 1, len(xs) * p // 100)] for p in ps} | {"mean": round(st.mean(xs), 1), "max": xs[-1]}


def main():
    set_seed(42)
    catalog, train, test, taxonomy = load_all()
    out = {}
    out["sizes"] = {"catalog": len(catalog), "train": len(train), "test": len(test), "taxonomy": len(taxonomy)}
    out["keys"] = {"catalog": sorted(catalog[0]), "train": sorted(train[0]), "test": sorted(test[0]), "review": sorted(train[0]["reviews"][0])}

    # catalog field coverage and length (whitespace tokens)
    fields = ["title", "store", "features", "description"]
    out["catalog_types"] = {f: collections.Counter(type(c.get(f)).__name__ for c in catalog) for f in fields}
    txt = lambda v: " ".join(v) if isinstance(v, list) else (v or "")
    out["catalog_empty_rate"] = {f: round(sum(not txt(c.get(f)).strip() for c in catalog) / len(catalog), 4) for f in fields}
    out["catalog_len_words"] = {f: pct([len(txt(c.get(f)).split()) for c in catalog]) for f in fields}
    out["catalog_all_meta_len"] = pct([sum(len(txt(c.get(f)).split()) for f in fields) for c in catalog])
    out["catalog_only_title"] = round(sum(all(not txt(c.get(f)).strip() for f in fields[1:]) for c in catalog) / len(catalog), 4)
    titles = collections.Counter(txt(c["title"]).strip().lower() for c in catalog)
    out["duplicate_titles"] = {"distinct": len(titles), "items_sharing_a_title": sum(v for v in titles.values() if v > 1), "top": titles.most_common(3)}
    out["stores"] = {"distinct": len({c["store"] for c in catalog}), "top": collections.Counter(c["store"] for c in catalog).most_common(5)}

    # reviews
    out["reviews_per_instance"] = {"train": collections.Counter(len(q["reviews"]) for q in train), "test": collections.Counter(len(q["reviews"]) for q in test)}
    for name, qs in (("train", train), ("test", test)):
        out[f"{name}_review_len_words"] = pct([len(r["text"].split()) for q in qs for r in q["reviews"]])
        out[f"{name}_query_len_words"] = pct([sum(len(r["text"].split()) for r in q["reviews"]) for q in qs])
        out[f"{name}_rating"] = collections.Counter(r["rating"] for q in qs for r in q["reviews"])
        out[f"{name}_verified_rate"] = round(st.mean(r["verified_purchase"] for q in qs for r in q["reviews"]), 3)
        out[f"{name}_html_or_media_tag_rate"] = round(st.mean(bool(re.search(r"<br|\[\[VIDEOID|\[\[ASIN", r["text"])) for q in qs for r in q["reviews"]), 3)

    # H1: are train items unique, and how do ids relate to the catalog?
    cat_ids = [c["item_id"] for c in catalog]
    tr_ids = [q["item_id"] for q in train]
    out["H1"] = {
        "catalog_ids_unique": len(set(cat_ids)) == len(cat_ids),
        "train_items_distinct": len(set(tr_ids)),
        "train_items_all_in_catalog": set(tr_ids) <= set(cat_ids),
        "catalog_items_not_in_train": len(set(cat_ids) - set(tr_ids)),
        "test_instances": len(test),
        "slack_if_test_disjoint_from_train": len(set(cat_ids) - set(tr_ids)) - len(test),
    }
    # is there positional structure in ids? (train item index distribution over catalog order)
    pos = {i: k for k, i in enumerate(cat_ids)}
    tp = sorted(pos[i] for i in set(tr_ids))
    out["train_item_position_deciles"] = [sum(1 for p in tp if lo <= p < lo + 5000) for lo in range(0, 50000, 5000)]
    # exact duplicate review texts across train and test (same product reviewed in both?)
    tr_texts = {r["text"] for q in train for r in q["reviews"] if len(r["text"]) > 40}
    te_texts = [r["text"] for q in test for r in q["reviews"] if len(r["text"]) > 40]
    out["review_text_overlap_train_test"] = sum(t in tr_texts for t in te_texts)

    # categories
    cats = collections.Counter(q["category_path"] for q in train)
    out["categories"] = {
        "distinct_in_train": len(cats), "all_in_taxonomy": set(cats) <= set(taxonomy), "taxonomy_unused": len(set(taxonomy) - set(cats)),
        "per_cat": pct(list(cats.values())), "min": min(cats.values()), "depths": collections.Counter(len(p.split(" > ")) for p in taxonomy),
        "top_level": collections.Counter(p.split(" > ")[0] for p in taxonomy), "top": cats.most_common(3), "bottom": cats.most_common()[-3:],
    }

    # lexical signal: does the title/store string literally appear in the reviews?
    def norm(s): return re.sub(r"[^a-z0-9 ]", " ", s.lower())
    by_id = {c["item_id"]: c for c in catalog}
    store_hit = tok_overlap = 0
    for q in train:
        c = by_id[q["item_id"]]; rv = norm(" ".join(r["text"] for r in q["reviews"])); rset = set(rv.split())
        s = norm(c["store"]).strip()
        store_hit += bool(s) and f" {s} " in f" {rv} "
        tt = [w for w in norm(txt(c["title"])).split() if len(w) > 2]
        tok_overlap += (sum(w in rset for w in tt) / len(tt)) if tt else 0
    out["train_store_name_in_reviews_rate"] = round(store_hit / len(train), 3)
    out["train_mean_title_token_coverage_in_reviews"] = round(tok_overlap / len(train), 3)

    # instruction-like strings inside the data (prompt-injection / canary check).
    # Only locations and pattern names are recorded; matched text is never stored or printed.
    patterns = {
        "ignore_instructions": r"ignore (all|any|previous|the above)",
        "language_model": r"language model",
        "as_an_ai": r"as an ai\b",
        "chatgpt": r"chatgpt",
        "llm": r"\bllm\b",
        "system_prompt": r"system prompt",
        "prompt_instruction": r"\bprompt\b.{0,30}\b(instruction|ignore)",
        "if_you_are_ai": r"if you are an? (ai|assistant|model)",
    }
    patterns = {k: re.compile(v, re.I) for k, v in patterns.items()}

    def located_texts():
        for c in catalog:
            yield "catalog", c["item_id"], None, " ".join(txt(c.get(f)) for f in fields)
        for name, qs in (("train", train), ("test", test)):
            for q in qs:
                for j, r in enumerate(q["reviews"]):
                    yield name, q["query_id"], j, r["text"]
        for k, t in enumerate(taxonomy):
            yield "taxonomy", f"line_{k + 1}", None, t

    hits = collections.Counter(); locations = []
    for source, ident, review_idx, t in located_texts():
        matched = [k for k, p in patterns.items() if p.search(t)]
        if matched:
            hits[source] += 1
            locations.append({"source": source, "id": ident, "review_idx": review_idx, "patterns": matched})
    out["instruction_like_hits"] = dict(hits); out["instruction_like_locations"] = locations

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "eda.json").write_text(json.dumps(out, indent=1, default=lambda o: dict(o) if isinstance(o, collections.Counter) else str(o), ensure_ascii=False))
    print(json.dumps(out, indent=1, default=lambda o: dict(o) if isinstance(o, collections.Counter) else str(o), ensure_ascii=False))


if __name__ == "__main__":
    main()
