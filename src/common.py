"""Shared utilities: seeding, paths, data loading, and Kaggle submission writing."""
import csv
import json
import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data" / "project_release"))
CACHE_DIR = ROOT / "cache"
OUTPUT_DIR = ROOT / "outputs"
TOP_K = 10
N_CATALOG = 50_000
N_TEST = 19_858


def set_seed(seed: int = 42) -> None:
    """Fix every source of randomness, as required by the project guideline."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_json(name: str):
    with (DATA_DIR / name).open("r", encoding="utf-8") as f:
        return json.load(f)


def load_all():
    """Return (catalog, train, test, taxonomy)."""
    catalog = load_json("catalog.json")
    train = load_json("train_gold.json")
    test = load_json("test_queries.json")
    taxonomy = (DATA_DIR / "category_taxonomy.txt").read_text(encoding="utf-8").splitlines()
    return catalog, train, test, [t for t in taxonomy if t.strip()]


def write_submission(predictions: dict, test_queries: list, catalog_ids: set, path: Path) -> None:
    """Write `query_id,item_id_1..item_id_10` in the original test order, with the dummy baseline's checks."""
    fieldnames = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fieldnames)
        for inst in test_queries:
            ranked = list(predictions[inst["query_id"]])
            assert len(ranked) == TOP_K and len(set(ranked)) == TOP_K, inst["query_id"]
            assert all(i in catalog_ids for i in ranked), inst["query_id"]
            writer.writerow([inst["query_id"]] + ranked)
    print(f"Saved {len(test_queries):,} rows to {path}")
