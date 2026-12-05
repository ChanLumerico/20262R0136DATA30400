"""Create the fixed local validation split: 18k train / 2k val queries, stratified by category.

Each train item appears in exactly one query, so a query-level split is also an item-level split.
Usage: python -m src.split [--force]
"""
import argparse
import json

from sklearn.model_selection import train_test_split

from src.common import SPLIT_PATH, load_json, set_seed

N_VAL = 2000
SEED = 42


def main():
    set_seed(SEED)
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite an existing split file")
    args = ap.parse_args()
    if SPLIT_PATH.exists() and not args.force:
        print(f"{SPLIT_PATH} exists; keeping it (use --force to regenerate)")
        return

    train = load_json("train_gold.json")
    ids = [q["query_id"] for q in train]
    cats = [q["category_path"] for q in train]
    _, val_ids = train_test_split(ids, test_size=N_VAL, stratify=cats, random_state=SEED)
    val_set = set(val_ids)
    record = {
        "seed": SEED,
        "stratify": "category_path",
        "n_train": len(ids) - len(val_set),
        "n_val": len(val_set),
        "n_val_categories": len({c for i, c in zip(ids, cats) if i in val_set}),
        "val_query_ids": sorted(val_set),
    }
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(json.dumps(record, indent=1))
    print(f"Saved split to {SPLIT_PATH}: {record['n_train']} train / {record['n_val']} val, "
          f"{record['n_val_categories']} categories in val")


if __name__ == "__main__":
    main()
