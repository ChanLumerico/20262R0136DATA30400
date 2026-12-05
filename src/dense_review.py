"""Dense review-to-review route: represent each train item by the embedding of its own train reviews.

The lexical review route (A7, C2) matches the query's words against an item's train reviews with BM25. Here the
same match is made in the embedding space of a dense experiment (e.g. B3): an item's train reviews are encoded
exactly like a query (same encoder, reviews joined with " | ", --query-max-len of that experiment), and the score
is the similarity between the query embedding and that review embedding. Only train items have such a review document.

Scenarios (the same as C2 in src.fusion):
  V1    queries = val (5 reviews); review docs = train-split items (5 reviews). Val golds have no review document,
        so this measures only false matches (the cost for test queries whose gold is not a train item).
  V2s   queries = val reviews 0-2; review docs = train-split items (5 reviews) + val items (reviews 3-4).
  test  queries = test (5 reviews); review docs = all 20k train items (5 reviews).
Val scenarios are skipped for --train-all experiments (their encoder was trained on the val items).
Similarities: dot (the encoder's training similarity) and cos (length-normalized); both are saved.

Usage: python -m src.dense_review --dense-exp B3_ft_msmarco_listwise     # needs checkpoints/<exp>/ on this machine
       python -m src.dense_review --dense-exp smoke_dr --limit 200       # smoke test on a tiny-random experiment
Outputs: results/DR_<exp>.json (route-alone recall on V2s, z-score diagnostics) and
results/cands/DR_<exp>_<sim>_<scenario>.npz with the keys of the dense candidates (query_ids, item_idx = catalog
index, scores, score_mean, score_std over all review docs), so src.fusion.load_dense reads them unchanged.
"""
import argparse
import json
import platform
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.common import RESULTS_DIR, SMOKE_DIR, load_all, load_split, save_result, set_seed
from src.dense import SAVE_DEPTH, TINY, Runner, latest_checkpoint, save_cands
from src.exp_a7 import V2_DOC_REVIEWS, V2_QUERY_REVIEWS
from src.metrics import gold_ranks, summarize

ALL5 = (0, 1, 2, 3, 4)


def subset(rows: list, sel) -> list:
    return [{"reviews": [q["reviews"][j] for j in sel]} for q in rows]


def dense_config(exp: str, smoke: bool) -> dict:
    for d in ((SMOKE_DIR, RESULTS_DIR) if smoke else (RESULTS_DIR,)):
        p = d / f"{exp}.json"
        if p.exists():
            return json.loads(p.read_text())["config"]
    raise FileNotFoundError(f"{exp}.json not found in results/ (or outputs/smoke/ for --limit runs)")


def build_runner(exp: str, cfg: dict, args, catalog: list):
    """Runner with the dense experiment's settings and its final checkpoint (or the base model for zero-shot runs)."""
    ns = argparse.Namespace(
        model=cfg["model"], model_path=None, pooling=cfg["pooling_resolved"], sim=cfg["sim_resolved"],
        scale=cfg["scale_resolved"], query_mode=cfg["query_mode"], query_max_len=cfg["query_max_len"],
        review_max_len=cfg["review_max_len"], doc_max_len=cfg["doc_max_len"], query_prefix=cfg["query_prefix"],
        doc_prefix=cfg["doc_prefix"], encode_batch_size=args.encode_batch_size or cfg["encode_batch_size"],
        device=args.device, amp=args.amp)
    epoch, ckpt = 0, None
    if cfg["mode"] == "train":
        epoch, ckpt = latest_checkpoint(exp)
        if ckpt is None or epoch != cfg["epochs"]:
            raise FileNotFoundError(f"final checkpoint of {exp} (epoch {cfg['epochs']}) not found under checkpoints/{exp}/")
        if cfg["model"] != TINY:
            ns.model_path = str(ckpt)
    runner = Runner(ns, catalog)
    if ckpt is not None and cfg["model"] == TINY:
        runner.enc.model.load_state_dict(torch.load(ckpt / "tiny_model.pt", map_location="cpu"))
    runner.enc.eval()
    return runner, epoch


def quantiles(x: np.ndarray) -> dict:
    if len(x) == 0:
        return {}
    p = np.percentile(x, (10, 50, 90))
    return {"p10": round(float(p[0]), 3), "p50": round(float(p[1]), 3), "p90": round(float(p[2]), 3), "mean": round(float(x.mean()), 3)}


def main():
    set_seed(42)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dense-exp", required=True, help="dense experiment id (results/<id>.json and checkpoints/<id>/)")
    ap.add_argument("--sims", default="dot,cos")
    ap.add_argument("--encode-batch-size", type=int, default=None, help="default: the dense experiment's value")
    ap.add_argument("--limit", type=int, default=None, help="first N train-split/val/test queries (smoke test)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--amp", choices=("auto", "on", "off"), default="auto", help="auto: on for CUDA")
    args = ap.parse_args()
    exp, smoke, sims = args.dense_exp, args.limit is not None, [s for s in args.sims.split(",") if s]
    out_id = f"DR_{exp}"
    out_dir = SMOKE_DIR if smoke else RESULTS_DIR
    (out_dir / "cands").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    cfg = dense_config(exp, smoke)
    catalog, train, test, _ = load_all()
    val_ids = load_split()
    index = {c["item_id"]: k for k, c in enumerate(catalog)}
    tr = [q for q in train if q["query_id"] not in val_ids][:args.limit]
    val = [q for q in train if q["query_id"] in val_ids][:args.limit]
    test = test[:args.limit] if smoke else test
    item_tr = np.array([index[q["item_id"]] for q in tr], np.int32)
    item_val = np.array([index[q["item_id"]] for q in val], np.int32)
    with_val = not cfg.get("train_all", False)

    runner, epoch = build_runner(exp, cfg, args, catalog)
    print(f"[{out_id}] device={runner.device} amp={runner.amp} sim={runner.sim} pooling={runner.enc.pooling} "
          f"checkpoint_epoch={epoch} train-split={len(tr):,} val={len(val):,} test={len(test):,} val_scenarios={with_val}")

    te = time.time()
    E = {"tr5": runner.encode_queries(tr), "val5": runner.encode_queries(val), "test5": runner.encode_queries(test)}
    if with_val:
        E["val_q"] = runner.encode_queries(subset(val, V2_QUERY_REVIEWS))
        E["val_d"] = runner.encode_queries(subset(val, V2_DOC_REVIEWS))
    encode_sec = round(time.time() - te, 1)
    print(f"[{out_id}] encoded {sum(len(e) for e in E.values()):,} review sets in {encode_sec:.0f}s")

    # scenario -> (query ids, query embeddings, review-doc embeddings, catalog index of each review doc)
    scen = {"test": ([q["query_id"] for q in test], E["test5"], torch.cat([E["tr5"], E["val5"]]), np.concatenate([item_tr, item_val]))}
    if with_val:
        vq = [q["query_id"] for q in val]
        scen["V1"] = (vq, E["val5"], E["tr5"], item_tr)
        scen["V2s"] = (vq, E["val_q"], torch.cat([E["tr5"], E["val_d"]]), np.concatenate([item_tr, item_val]))

    metrics, diag, gold_rank, cands = {}, {}, {}, []
    for sc_name, (qids, Q, D, items) in scen.items():
        for sim in sims:
            Qs, Ds = (F.normalize(Q, dim=-1), F.normalize(D, dim=-1)) if sim == "cos" else (Q, D)
            idx, sc, mu, sd = runner.search(Qs, Ds, min(SAVE_DEPTH, D.shape[0]))
            cat_idx = items[idx]
            path = out_dir / "cands" / f"{out_id}_{sim}_{sc_name}.npz"
            save_cands(path, qids, (cat_idx.astype(np.int32), sc, mu, sd))
            cands.append(path.name)
            z = (sc - mu[:, None]) / (sd[:, None] + 1e-9)
            key = f"{sc_name}_{sim}"
            diag[key] = {"n_queries": len(qids), "n_review_docs": int(D.shape[0]), "z_top1": quantiles(z[:, 0]),
                         "z_at10": quantiles(z[:, min(9, z.shape[1] - 1)]), "z_last": quantiles(z[:, -1])}
            line = f"[{out_id}] {key:<10} docs={D.shape[0]:,} z_top1 p50={diag[key]['z_top1']['p50']} z_last p50={diag[key]['z_last']['p50']}"
            if sc_name == "V2s":  # val golds have a review document here, so the route alone can be scored
                ranks = gold_ranks(cat_idx, item_val)
                m = {k: v for k, v in summarize(ranks, ks=(10, 100)).items()}
                metrics[key] = m
                gold_rank[key] = dict(zip(qids, ranks.tolist()))
                hit = ranks >= 0
                diag[key]["z_gold_when_in_top"] = quantiles(z[hit, ranks[hit]])
                line += f" | route alone R@10={m['recall@10']:.4f} R@100={m['recall@100']:.4f}"
            print(line)

    env = {"device": str(runner.device), "torch": torch.__version__, "python": platform.python_version(),
           "gpu": torch.cuda.get_device_name(0) if runner.device.type == "cuda" else None}
    config = {"dense_exp": exp, "checkpoint_epoch": epoch, "sims": sims, "save_depth": SAVE_DEPTH,
              "v2_query_reviews": list(V2_QUERY_REVIEWS), "v2_doc_reviews": list(V2_DOC_REVIEWS), "limit": args.limit,
              "dense_config": {k: cfg.get(k) for k in ("model", "pooling_resolved", "sim_resolved", "query_mode",
                                                       "query_max_len", "train_all", "epochs", "loss")}}
    save_result(out_id, config, metrics, smoke=smoke, env=env, diagnostics=diag, cands=cands, encode_sec=encode_sec,
                runtime_sec=round(time.time() - t0, 1), gold_rank=gold_rank)
    print(f"[{out_id}] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
