"""Shared utilities: seeding, paths, data loading, validation split, result logging, and Kaggle submission writing."""
import csv
import datetime
import functools
import hashlib
import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np

# No compute kernels fetched from the Hugging Face Hub (transformers 5 swaps them into models by default on CUDA):
# the same PyTorch ops run on CUDA, MPS and CPU, and a run needs no network once the weights are cached.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data" / "project_release"))
# RESULTS_DIR, SUBMISSION_DIR and CACHE_DIR can be redirected (scripts/run.sh writes a reproduction under outputs/repro)
CACHE_DIR = Path(os.environ.get("CACHE_DIR", ROOT / "cache"))
OUTPUT_DIR = ROOT / "outputs"
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
SUBMISSION_DIR = Path(os.environ.get("SUBMISSION_DIR", ROOT / "submissions"))
SMOKE_DIR = OUTPUT_DIR / "smoke"  # results of --limit runs (gitignored)
SPLIT_PATH = RESULTS_DIR / "split_val.json"
DATA_FILES = ("catalog.json", "train_gold.json", "test_queries.json", "category_taxonomy.txt")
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


def load_split():
    """Return the fixed set of validation query_ids written by `python -m src.split`."""
    if not SPLIT_PATH.exists():
        raise FileNotFoundError(f"{SPLIT_PATH} not found; run `python -m src.split` first")
    return set(json.loads(SPLIT_PATH.read_text())["val_query_ids"])


@functools.lru_cache(maxsize=1)
def data_md5() -> dict:
    out = {}
    for name in DATA_FILES:
        h = hashlib.md5()
        with (DATA_DIR / name).open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        out[name] = h.hexdigest()
    return out


def git_state() -> dict:
    """Read-only git info (commit hash and whether the working tree had uncommitted changes)."""
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def save_result(exp_id: str, config: dict, metrics: dict, smoke: bool = False, **extra) -> Path:
    """Write results/<exp_id>.json (or outputs/smoke/<exp_id>.json for --limit runs)."""
    out_dir = SMOKE_DIR if smoke else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "exp_id": exp_id,
        "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(),
        "data_md5": data_md5(),
        "config": config,
        "metrics": metrics,
        **extra,
    }
    path = out_dir / f"{exp_id}.json"
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False))
    return path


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
