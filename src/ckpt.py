"""Checkpoint housekeeping for dense runs: drop optimizer states of finished runs and export final weights in fp16.

  python -m src.ckpt prune  <exp_id> [--keep-latest]  strip optimizer/scheduler from checkpoints/<exp_id>/epoch_*/state.pt
                                                      (history and epoch are kept, so finished runs still load and skip)
  python -m src.ckpt export <exp_id>                  fp16 copy of the last epoch -> checkpoints/export/<exp_id>_fp16.tar.gz

The optimizer state (AdamW: two fp32 moments per weight) is about twice the model size and is only needed to resume
an unfinished run. The export bundles the fp16 weights, the tokenizer, and the retrieval settings (pooling, similarity,
max lengths) from results/<exp_id>.json, so the archive alone is enough to encode queries and documents.
"""
import argparse
import json
import os
import shutil
import tarfile
from pathlib import Path

import torch

from src.common import RESULTS_DIR, ROOT, SMOKE_DIR, set_seed

CKPT_DIR = Path(os.environ.get("CKPT_DIR", ROOT / "checkpoints"))  # redirected by scripts/run.sh
EXPORT_DIR = CKPT_DIR / "export"


def epoch_dirs(exp_id: str) -> list:
    d = CKPT_DIR / exp_id
    return [p for _, p in sorted((int(p.name.split("_")[1]), p) for p in d.glob("epoch_*") if (p / "state.pt").exists())] if d.exists() else []


def strip_optimizer(exp_id: str, keep_latest: bool = False) -> int:
    """Remove optimizer/scheduler entries from state.pt files; returns bytes freed."""
    dirs = epoch_dirs(exp_id)
    freed = 0
    for p in dirs[:-1] if keep_latest else dirs:
        f = p / "state.pt"
        state = torch.load(f, map_location="cpu")
        if "optimizer" not in state:
            continue
        before = f.stat().st_size
        torch.save({k: v for k, v in state.items() if k not in ("optimizer", "scheduler")}, f)
        freed += before - f.stat().st_size
    return freed


def run_config(exp_id: str) -> dict:
    for d in (RESULTS_DIR, SMOKE_DIR):
        p = d / f"{exp_id}.json"
        if p.exists():
            return json.loads(p.read_text())["config"]
    raise FileNotFoundError(f"results/{exp_id}.json not found")


def export_fp16(exp_id: str) -> Path:
    dirs = epoch_dirs(exp_id)
    if not dirs:
        raise FileNotFoundError(f"no checkpoint under {CKPT_DIR / exp_id}")
    src = dirs[-1]
    cfg = run_config(exp_id)
    out = EXPORT_DIR / f"{exp_id}_fp16"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    if (src / "tiny_model.pt").exists():  # smoke-test model: plain state dict
        sd = torch.load(src / "tiny_model.pt", map_location="cpu")
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in sd.items()}, out / "tiny_model.pt")
    else:
        from transformers import AutoModel, AutoTokenizer
        AutoModel.from_pretrained(src).half().save_pretrained(out)
        AutoTokenizer.from_pretrained(src).save_pretrained(out)
    keys = ("model", "pooling_resolved", "sim_resolved", "query_mode", "query_max_len", "review_max_len", "doc_max_len",
            "query_prefix", "doc_prefix", "epochs", "loss", "train_all")
    meta = {k: cfg.get(k) for k in keys}
    meta.update(exp_id=exp_id, source_checkpoint=str(src.relative_to(ROOT)), dtype="float16",
                query_format="reviews cleaned and joined with ' | '", doc_format="title | store | features | description")
    (out / "retrieval_config.json").write_text(json.dumps(meta, indent=1))
    archive = EXPORT_DIR / f"{exp_id}_fp16.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(out, arcname=out.name)
    return archive


def main():
    set_seed(42)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("prune", "export"))
    ap.add_argument("exp_id")
    ap.add_argument("--keep-latest", action="store_true", help="prune: keep the optimizer state of the latest epoch")
    args = ap.parse_args()
    if args.action == "prune":
        freed = strip_optimizer(args.exp_id, args.keep_latest)
        print(f"[{args.exp_id}] optimizer states stripped, {freed / 2**20:.0f} MiB freed")
    else:
        path = export_fp16(args.exp_id)
        print(f"[{args.exp_id}] exported {path.relative_to(ROOT)} ({path.stat().st_size / 2**20:.0f} MiB)")


if __name__ == "__main__":
    main()
