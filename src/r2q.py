"""Experiment Q1R (note 42): the fine-tuned Qwen3-Reranker Q1 (note 33) reads a candidate's train reviews in place of
its listing, as a second review-to-review score next to R2.

Why (note 41): the largest remaining error is not knowing, per query, whether the gold is a train item (oracle regime
0.8187 -> 0.877 on val). The gate and the train-item expert judge that from how well the query reviews match a
candidate's train reviews, today measured by R2 (a bert-base review-to-review cross-encoder). Q1 is the strongest model
we have for "reviews <-> product"; its fine-tuning never showed it reviews on the document side, so this is a pilot
with a val rule (note 42), not a tuned model.
No training: checkpoints/Q1_ce/final with Q1's prompt and lengths (results/Q1_ce.json: max_len 768, query side at most
384 tokens); the document side is the candidate's train reviews with the same balanced truncation (every review keeps
its head), at most 768 - prompt - 384 tokens. Before scoring, a few stored Q1 val pairs are re-scored as a weight check.
Pairs: per query, the K candidates with train reviews ranked highest by the note-41 stack (results/cands/G1_val_scores.npz,
cross-fitted; G1_test_scores.npz), in the scenarios of src.route_stack: V1 (query = 5 reviews; train-split products
carry their 5 reviews), V2* (query = reviews 0-2; val products carry reviews 3-4) and test (5 against 5).
Output: results/cands/<out>_{V1,V2s,test}.npz, n x L logits aligned with the lists (NaN: not scored).
Usage: python -m src.r2q --splits val      (V1 + V2*; judged with src.route_stack --features ...,q1r)
       python -m src.r2q --splits test
       python -m src.r2q --limit 3 --k 2 --device cpu   (smoke test, outputs/smoke)
"""
import argparse
import json
import platform
import time
from types import SimpleNamespace

import numpy as np
import torch

from src.ckpt import CKPT_DIR
from src.common import RESULTS_DIR, SMOKE_DIR, load_all, load_split, save_result, set_seed
from src.dense import get_device, review_texts
from src.exp_a7 import V2_DOC_REVIEWS, V2_QUERY_REVIEWS
from src.rerank import QwenPieces, load_model, score

ALL5 = (0, 1, 2, 3, 4)


class ReviewPieces(QwenPieces):
    """Q1's prompt layout with the candidate's train reviews as the Document. Keys are (scenario, query id) and
    (scenario, item): the same product carries different reviews in V2* than in V1 / test."""

    def __init__(self, tok, max_len: int, query_budget: int):
        super().__init__(tok, max_len, query_budget)
        self.doc_budget = max_len - self.extra - query_budget

    def add_sides(self, store: dict, texts: dict, budget: int):
        """texts: key -> review strings; each review is cut to `budget` tokens, then src.rerank.Pieces.join balances
        them within `budget` (join reads self.query_budget, set here for the call)."""
        new = [k for k in texts if k not in store]
        if not new:
            return
        flat = self.encode([t for k in new for t in texts[k]], budget)
        keep, self.query_budget = self.query_budget, budget
        try:
            i = 0
            for k in new:
                n = len(texts[k])
                store[k] = self.join(flat[i:i + n])
                i += n
        finally:
            self.query_budget = keep


def main():
    set_seed(42)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="Q1_ce", help="weights in checkpoints/<ckpt>/final")
    ap.add_argument("--ref", default="Q1_ce", help="results/<ref>.json: Q1's max_len / query_budget")
    ap.add_argument("--check-ref", default="Q1u230_ce", help="stored Q1 val logits for the weight check")
    ap.add_argument("--source", default="G1", help="stack scores that pick the candidates: results/cands/<source>_{val,test}_scores.npz")
    ap.add_argument("--r2r", default="R2u230_r2r", help="which candidates carry train reviews: results/cands/<r2r>_{V1,V2s,test}.npz")
    ap.add_argument("--k", type=int, default=10, help="candidates with train reviews scored per query")
    ap.add_argument("--splits", default="val", help="val (V1 + V2*) and/or test, comma-separated")
    ap.add_argument("--score-batch-size", type=int, default=16)
    ap.add_argument("--check", type=int, default=32, help="stored Q1 val pairs re-scored before the run")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N queries per scenario")
    ap.add_argument("--out-id", default="Q1R_r2q")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    t0 = time.time()
    splits = args.splits.split(",")
    smoke = args.limit is not None
    out_dir = SMOKE_DIR if smoke else RESULTS_DIR
    (out_dir / "cands").mkdir(parents=True, exist_ok=True)
    ref = json.loads((RESULTS_DIR / f"{args.ref}.json").read_text())["config"]
    max_len, q_budget = ref["max_len"], ref["query_budget"]

    catalog, train, test, _ = load_all()
    index = {c["item_id"]: k for k, c in enumerate(catalog)}
    val_ids = load_split()
    owner = {index[q["item_id"]]: q for q in train}  # every train product is the gold of exactly one train query
    assert len(owner) == len(train)
    val_items = {index[q["item_id"]] for q in train if q["query_id"] in val_ids}
    by_id = {q["query_id"]: q for q in train}
    assert not set(by_id) & {q["query_id"] for q in test}
    by_id.update({q["query_id"]: q for q in test})
    texts_of = {}

    def reviews(q: dict, sel: tuple) -> list:
        if q["query_id"] not in texts_of:
            texts_of[q["query_id"]] = review_texts(q)
        return [texts_of[q["query_id"]][j] for j in sel]

    device = get_device(args.device)
    amp = device.type == "cuda"  # as src.rerank: autocast on CUDA only, float16 for Qwen3-Reranker
    sargs = SimpleNamespace(score_batch_size=args.score_batch_size, score_half="off", amp_dtype="fp16" if amp else None, compile="off")
    tok, model = load_model(str(CKPT_DIR / args.ckpt / "final"), [])
    env = {"device": str(device), "amp": amp, "torch": torch.__version__, "python": platform.python_version(),
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}
    print(f"[{args.out_id}] {CKPT_DIR / args.ckpt / 'final'} on {device} ({time.time() - t0:.0f}s)", flush=True)

    # weight check: re-score stored Q1 val pairs (query reviews vs listing)
    ce = np.load(RESULTS_DIR / "cands" / f"{args.check_ref}_val.npz")
    rng = np.random.default_rng(42)
    rows = rng.choice(len(ce["query_ids"]), args.check, replace=False)
    cols = rng.integers(0, 10, args.check)
    Pq = QwenPieces(tok, max_len, q_budget)
    qs = [by_id[str(ce["query_ids"][r])] for r in rows]
    items = ce["item_idx"][rows, cols].astype(np.int64)
    Pq.add_queries(qs)
    Pq.add_items(catalog, items)
    got, _ = score(model, Pq, list(zip([q["query_id"] for q in qs], items.tolist())), sargs, device, amp, "check")
    check = round(float(np.abs(got - ce["ce"][rows, cols]).max()), 4)
    print(f"[{args.out_id}] weight check: {args.check} stored Q1 val pairs, max |difference| {check}", flush=True)
    assert check < 0.1, "the checkpoint does not reproduce the stored Q1 logits"

    P = ReviewPieces(tok, max_len, q_budget)
    scen = []
    if "val" in splits:
        scen += [("V1", ALL5, lambda k: None if k in val_items else ALL5),
                 ("V2s", V2_QUERY_REVIEWS, lambda k: V2_DOC_REVIEWS if k in val_items else ALL5)]
    if "test" in splits:
        scen += [("test", ALL5, lambda k: ALL5)]
    runs = {}
    for name, q_rev, doc_of in scen:
        S = np.load(RESULTS_DIR / "cands" / f"{args.source}_{'test' if name == 'test' else 'val'}_scores.npz")
        qids = S["query_ids"].tolist()
        I, sc = S["item_idx"].astype(np.int64), S["ltr" if name == "test" else name].astype(np.float64)
        R = np.load(RESULTS_DIR / "cands" / f"{args.r2r}_{name}.npz")
        pos = {q: i for i, q in enumerate(R["query_ids"].tolist())}
        rr = np.array([pos[q] for q in qids])
        assert (R["item_idx"][rr].astype(np.int64) == I).all(), f"{name}: lists differ from {args.r2r}"
        has = ~np.isnan(R["r2r"][rr])
        n = len(qids) if args.limit is None else args.limit
        I, sc, has, qids = I[:n], sc[:n], has[:n], qids[:n]
        expect = np.array([[k in owner and doc_of(k) is not None for k in row] for row in I.tolist()])
        assert (expect == has).all(), f"{name}: candidates with train reviews differ from {args.r2r}"
        top = np.argsort(-np.where(has, sc, -np.inf), 1, kind="stable")[:, :args.k]
        ok = np.take_along_axis(has, top, 1)
        qtexts, dtexts, pairs, where = {}, {}, [], []
        for i, q in enumerate(qids):
            qtexts[(name, q)] = reviews(by_id[q], q_rev)
            for c in top[i][ok[i]].tolist():
                k = int(I[i, c])
                if (name, k) not in dtexts:
                    dtexts[(name, k)] = reviews(owner[k], doc_of(k))
                pairs.append(((name, q), (name, k)))
                where.append((i, c))
        P.add_sides(P.Q, qtexts, q_budget)
        P.add_sides(P.D, dtexts, P.doc_budget)
        print(f"[{args.out_id}] {name}: {len(qids):,} queries, {len(pairs):,} pairs ({time.time() - t0:.0f}s)", flush=True)
        out, info = score(model, P, pairs, sargs, device, amp, name)
        M = np.full(I.shape, np.nan, np.float32)
        w = np.array(where)
        M[w[:, 0], w[:, 1]] = out
        np.savez_compressed(out_dir / "cands" / f"{args.out_id}_{name}.npz", query_ids=np.array(qids), item_idx=I.astype(np.int32), q1r=M)
        runs[name] = info | {"queries": len(qids)}
        print(f"[{args.out_id}] {name}: done {info}", flush=True)

    prev = out_dir / f"{args.out_id}.json"
    scenarios = json.loads(prev.read_text())["metrics"]["scenarios"] if prev.exists() else {}
    scenarios.update(runs)
    config = {"ckpt": f"checkpoints/{args.ckpt}/final", "max_len": max_len, "query_budget": q_budget, "doc_budget": P.doc_budget,
              "source": args.source, "r2r_mask": args.r2r, "k": args.k, "score_batch_size": args.score_batch_size, "limit": args.limit}
    save_result(args.out_id, config, {"scenarios": scenarios, "weight_check_max_abs_diff": check}, smoke=smoke, env=env,
                runtime_sec=round(time.time() - t0, 1))
    print(f"[{args.out_id}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
