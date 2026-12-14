"""Experiment R2: a review-to-review cross-encoder ("are these reviews about the same product?") for the candidates
that carry train reviews.

Why (note 35): about half of the test golds are train items, which come with five other reviews of the same product.
R1 (src.route_stack) compares the query reviews with an item's train reviews only through BM25 / dense similarity and
review times. R2 learns that comparison directly: a BERT cross-encoder reads
    [CLS] query reviews [SEP] the item's train reviews [SEP]
and outputs one logit. Its score becomes one more feature of the route-aware stack.
Training data needs no labels beyond the train split: every epoch, the five reviews of each train-split product are
split at random into a query side (2 or 3 reviews) and a document side (the rest) -> one positive pair. The 7 negatives
are other train-split products from the hard-negative pool of src.rerank (cache/M2_negatives.npz: B3s top-50 U BM25
top-50 by catalog text, i.e. products that look alike), restricted to products that carry reviews; each is represented
by a random subset of its reviews of the same size as the positive document side, so the number of reviews tells
nothing. Val products are never used for training. Listwise softmax loss, 16 queries per step (the M4 recipe).
Balanced truncation on both sides (every review keeps its head); the query side gets at most half of the 512 tokens.
Scoring: every candidate with train reviews in the val C1 top-100 lists, in the two validation scenarios of
src.route_stack (V1: query = 5 reviews, train-split products carry 5 reviews; V2*: query = reviews 0-2, val products
carry reviews 3-4), and in the #31 test lists (5 against 5) -> results/cands/R2_r2r_{V1,V2s,test}.npz (n x 100 logits
aligned with the lists, NaN for items without train reviews).
Usage: python -m src.r2r                    (train, then score val and test; weights in checkpoints/R2_r2r/final)
       python -m src.r2r --limit 64 --epochs 1   (smoke test: 64 train products, 20 val / 20 test queries)
       python -m src.r2r --extend-from R2_r2r --out-id R2d200_r2r --val-lists C1_B3_alpha0.2_d200_val \
           --test-lists T1_test_C2_B3_a0.2_w0.3_t4_d200   (no training: score ranks 101-200 of the depth-200 lists, note 39)
"""
import argparse
import math
import platform
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.ckpt import CKPT_DIR
from src.common import CACHE_DIR, RESULTS_DIR, SMOKE_DIR, load_all, load_split, save_result, set_seed
from src.dense import autocast, clean, get_device, make_scaler
from src.rerank import find_result, load_model

INIT = "sentence-transformers/msmarco-bert-base-dot-v5"  # on the Mac Studio already; M2 pilot: within 0.01 of bert-base
LISTS = "M4k100_ce"                                      # val: C1 top-100 lists; test: the #31 lists (C2 top-100)
N_REV = 5


class Sides:
    """Token ids of single reviews and the pair layout [CLS] query reviews [SEP] document reviews [SEP]."""

    def __init__(self, tok, max_len: int):
        self.tok, self.max_len = tok, max_len
        self.cls, self.sep, self.pad = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
        bar = tok.convert_tokens_to_ids("|")
        self.bar = bar if bar is not None and bar != tok.unk_token_id else self.sep
        self.q_budget = (max_len - 3) // 2

    def encode(self, texts: list) -> list:
        out = []
        for s in range(0, len(texts), 4096):
            ids = self.tok([clean(t).strip() for t in texts[s:s + 4096]], add_special_tokens=False, truncation=True,
                           max_length=self.max_len)["input_ids"]
            out += [np.asarray(x, np.int32) for x in ids]
        return out

    def join(self, parts: list, budget: int) -> np.ndarray:
        """Balanced truncation (as src.rerank.Pieces.join): short reviews hand their unused share to the others."""
        parts = [r for r in parts if len(r)]
        if not parts:
            return np.zeros(0, np.int32)
        alloc, left = [0] * len(parts), max(len(parts), budget - (len(parts) - 1))
        for k, i in enumerate(sorted(range(len(parts)), key=lambda j: len(parts[j]))):
            alloc[i] = min(len(parts[i]), left // (len(parts) - k))
            left -= alloc[i]
        out = []
        for k, (r, a) in enumerate(zip(parts, alloc)):
            if k:
                out.append(np.array([self.bar], np.int32))
            out.append(r[:a])
        return np.concatenate(out)

    def pair(self, q_parts: list, d_parts: list):
        q = self.join(q_parts, self.q_budget)
        d = self.join(d_parts, self.max_len - 3 - len(q))
        return np.concatenate(([self.cls], q, [self.sep], d, [self.sep])), len(q) + 2

    def batch(self, pairs: list, device) -> dict:
        seqs = [self.pair(q, d) for q, d in pairs]
        L = max(len(s) for s, _ in seqs)
        ids = np.full((len(seqs), L), self.pad, np.int64)
        tt, am = np.zeros_like(ids), np.zeros_like(ids)
        for r, (s, c) in enumerate(seqs):
            ids[r, :len(s)], am[r, :len(s)], tt[r, c:len(s)] = s, 1, 1
        return {k: torch.from_numpy(v).to(device) for k, v in (("input_ids", ids), ("token_type_ids", tt), ("attention_mask", am))}


@torch.no_grad()
def score_pairs(model, S: Sides, pairs: list, bs: int, device, amp, label: str) -> tuple:
    model.eval()
    lens = np.array([min(S.max_len, sum(len(x) + 1 for x in q) + sum(len(x) + 1 for x in d) + 3) for q, d in pairs])
    order = np.argsort(-lens, kind="stable")
    out = np.empty(len(pairs), np.float32)
    t = time.time()
    for b, s in enumerate(range(0, len(pairs), bs)):
        idx = order[s:s + bs]
        with autocast(device, amp):
            out[idx] = model(**S.batch([pairs[i] for i in idx], device)).logits.view(-1).float().cpu().numpy()
        if device.type == "mps" and b % 50 == 0:
            torch.mps.empty_cache()
        if b % 200 == 0:
            el = time.time() - t
            print(f"  [{label}] {s + len(idx):,}/{len(pairs):,} pairs ({el:.0f}s, {(s + len(idx)) / max(el, 1e-9):.0f} pairs/s)", flush=True)
    sec = time.time() - t
    return out, {"pairs": len(pairs), "sec": round(sec, 1), "pairs_per_sec": round(len(pairs) / max(sec, 1e-9), 1)}


def main():
    set_seed(42)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default=INIT)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--queries-per-step", type=int, default=16)
    ap.add_argument("--micro-queries", type=int, default=2)
    ap.add_argument("--score-batch-size", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: train products / 20 val and test queries")
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="gradient checkpointing: recompute activations in the backward pass (memory for compute)")
    ap.add_argument("--extend-from", default=None, help="no training: load checkpoints/<id>/final, keep the stored scores of "
                    "results/cands/<id>_{V1,V2s,test}.npz and score only the deeper ranks of --val-lists / --test-lists")
    ap.add_argument("--val-lists", default=None, help=f"val candidate lists in results/cands (default {LISTS}_val)")
    ap.add_argument("--test-lists", default=None, help=f"test candidate lists in results/cands (default {LISTS}_test)")
    ap.add_argument("--out-id", default="R2_r2r")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    t0 = time.time()
    smoke = args.limit is not None
    exp_id = args.out_id
    out_dir = SMOKE_DIR if smoke else RESULTS_DIR
    catalog, train, test, _ = load_all()
    index = {c["item_id"]: k for k, c in enumerate(catalog)}
    val_ids = load_split()
    pos_of_q = {q["query_id"]: p for p, q in enumerate(train)}
    item_pos = np.full(len(catalog), -1)
    for p, q in enumerate(train):
        item_pos[index[q["item_id"]]] = p
    is_val_item = np.zeros(len(catalog), bool)
    is_val_item[[index[q["item_id"]] for q in train if q["query_id"] in val_ids]] = True
    has_split = (item_pos >= 0) & ~is_val_item

    device = get_device(args.device)
    amp = device.type == "cuda"
    src = args.extend_from or exp_id
    root = src  # an extended run (e.g. R2d200_r2r) points back to the run that trained the weights (R2_r2r)
    while args.extend_from:
        try:
            nxt = find_result(root, smoke)["config"].get("extend_from")
        except FileNotFoundError:
            break
        if not nxt:
            break
        root = nxt
    ck = CKPT_DIR / (f"smoke_{root}" if smoke else root) / "final"
    tok, model = load_model(str(ck) if args.extend_from else args.init, [])
    model.to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    S = Sides(tok, args.max_len)
    RT = S.encode([r["text"] for q in train for r in q["reviews"]])
    RT = [RT[N_REV * p:N_REV * (p + 1)] for p in range(len(train))]
    print(f"[{exp_id}] init={args.init} device={device} train reviews tokenized ({time.time() - t0:.0f}s)", flush=True)

    if not args.extend_from:
        # ---------------- training on the train split
        neg = np.load(CACHE_DIR / "M2_negatives.npz")
        qpos = np.array([pos_of_q[q] for q in neg["query_ids"].tolist()])
        pools = []
        for p, a, b in zip(qpos, neg["b3"], neg["bm25"]):
            u = np.unique(np.concatenate((a, b)))
            u = u[has_split[u] & (u != index[train[p]["item_id"]])]
            pools.append(item_pos[u])
        if smoke:
            qpos, pools = qpos[:args.limit], pools[:args.limit]
        assert not any(train[p]["query_id"] in val_ids for p in qpos)
        split_pos = np.array([p for p, q in enumerate(train) if q["query_id"] not in val_ids])  # fallback pool
        G, n = args.group, len(qpos)
        steps_per_epoch = math.ceil(n / args.queries_per_step)
        total, warm = steps_per_epoch * args.epochs, int(args.warmup * steps_per_epoch * args.epochs)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
        scaler = make_scaler(device, amp)
        history = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            rng = np.random.default_rng(42 + epoch)
            perm = rng.permutation(n)
            te, run_loss, n_seq = time.time(), 0.0, 0
            for step, s in enumerate(range(0, n, args.queries_per_step)):
                block = perm[s:s + args.queries_per_step]
                opt.zero_grad(set_to_none=True)
                step_loss = 0.0
                for m in range(0, len(block), args.micro_queries):
                    qs = block[m:m + args.micro_queries]
                    pairs = []
                    for j in qs:
                        p = qpos[j]
                        order = rng.permutation(N_REV)
                        k = int(rng.integers(2, 4))
                        a, b = order[:k], order[k:]
                        pool = pools[j] if len(pools[j]) else split_pos
                        negs = rng.choice(pool, size=G - 1, replace=len(pool) < G - 1)
                        qa = [RT[p][i] for i in a]
                        pairs.append((qa, [RT[p][i] for i in b]))
                        for o in negs:
                            pairs += [(qa, [RT[o][i] for i in rng.choice(N_REV, size=len(b), replace=False)])]
                    with autocast(device, amp):
                        logits = model(**S.batch(pairs, device)).logits.view(len(qs), G).float()
                    loss = F.cross_entropy(logits, torch.zeros(len(qs), dtype=torch.long, device=device)) * len(qs) / len(block)
                    scaler.scale(loss).backward()
                    step_loss += loss.item()
                    n_seq += len(pairs)
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                if device.type == "mps":  # every step has new sequence lengths: without this the MPS cache fragments and
                    torch.mps.empty_cache()  # the run hits the memory cap after about 200 steps
                run_loss += step_loss
                if step % 50 == 0:
                    el = time.time() - te
                    print(f"  epoch {epoch} step {step}/{steps_per_epoch} loss {step_loss:.4f} ({el:.0f}s, {n_seq / max(el, 1e-9):.1f} seq/s)", flush=True)
            sec = time.time() - te
            history.append({"epoch": epoch, "train_loss": round(run_loss / max(1, steps_per_epoch), 4), "train_sec": round(sec, 1),
                            "train_seq_per_sec": round(n_seq / max(sec, 1e-9), 1)})
            print(f"  epoch {epoch} done: loss {history[-1]['train_loss']} in {sec:.0f}s", flush=True)
        ck.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ck)
        tok.save_pretrained(ck)
    else:
        history = []  # no training: the weights of --extend-from score the deeper ranks

    # ---------------- scoring: val (V1, V2*) and test, on the candidates that carry train reviews
    TT = S.encode([r["text"] for q in test for r in q["reviews"]])
    TT = [TT[N_REV * i:N_REV * (i + 1)] for i in range(len(test))]
    vname, tname = args.val_lists or f"{LISTS}_val", args.test_lists or f"{LISTS}_test"
    dv, dt = np.load(RESULTS_DIR / "cands" / f"{vname}.npz"), np.load(RESULTS_DIR / "cands" / f"{tname}.npz")
    nv = 20 if smoke else len(dv["query_ids"])
    nt = 20 if smoke else len(dt["query_ids"])
    vq, vI = dv["query_ids"][:nv].tolist(), dv["item_idx"][:nv].astype(np.int64)
    tq, tI = dt["query_ids"][:nt].tolist(), dt["item_idx"][:nt].astype(np.int64)
    test_pos = {q["query_id"]: i for i, q in enumerate(test)}
    all5, q3, d2 = list(range(N_REV)), [0, 1, 2], [3, 4]
    plans = {
        "V1": (vq, vI, lambda q: [RT[pos_of_q[q]][i] for i in all5], lambda it: all5 if has_split[it] else None),
        "V2s": (vq, vI, lambda q: [RT[pos_of_q[q]][i] for i in q3],
                lambda it: all5 if has_split[it] else (d2 if is_val_item[it] else None)),
        "test": (tq, tI, lambda q: TT[test_pos[q]], lambda it: all5 if item_pos[it] >= 0 else None),
    }
    timing, metrics = {}, {}
    (out_dir / "cands").mkdir(parents=True, exist_ok=True)
    gold_v = np.array([index[train[pos_of_q[q]]["item_id"]] for q in vq])
    for name, (qids, I, qside, dsel) in plans.items():
        M = np.full(I.shape, np.nan, np.float32)
        d0 = 0
        if args.extend_from:  # keep the stored scores of the first ranks (same items), score the rest
            old = np.load(out_dir / "cands" / f"{src}_{name}.npz")
            opos = {q: i for i, q in enumerate(old["query_ids"].tolist())}
            rows = np.array([opos[q] for q in qids])
            d0 = old["r2r"].shape[1]
            assert (old["item_idx"][rows].astype(np.int64) == I[:, :d0]).all(), f"{name}: stored lists differ from the first {d0} ranks"
            M[:, :d0] = old["r2r"][rows]
            if name not in metrics.get("check", {}):  # the reloaded weights must reproduce stored scores (as src.rerank extend)
                chk = [(i, r) for i in range(min(50, len(qids))) for r in range(d0) if not np.isnan(M[i, r])][:256]
                cs, _ = score_pairs(model, S, [(qside(qids[i]), [RT[item_pos[I[i, r]]][k] for k in dsel(int(I[i, r]))]) for i, r in chk],
                                    args.score_batch_size, device, amp, f"check {name}")
                diff = float(np.abs(cs - np.array([M[i, r] for i, r in chk])).max())
                metrics.setdefault("check", {})[name] = {"pairs": len(chk), "max_abs_diff": round(diff, 5)}
                print(f"[{exp_id}] {name}: re-scored {len(chk)} stored pairs, max |difference| {diff:.5f}", flush=True)
                assert diff < 0.1, f"{name}: the weights in {ck} do not reproduce the stored scores"
        pairs, where = [], []
        for i, q in enumerate(qids):
            qa = qside(q)
            for r, it in enumerate(I[i, d0:], d0):
                sel = dsel(int(it))
                if sel is not None:
                    pairs.append((qa, [RT[item_pos[it]][k] for k in sel]))
                    where.append((i, r))
        s, timing[name] = score_pairs(model, S, pairs, args.score_batch_size, device, amp, name)
        w = np.array(where)
        M[w[:, 0], w[:, 1]] = s
        np.savez_compressed(out_dir / "cands" / f"{exp_id}_{name}.npz", query_ids=np.array(qids), item_idx=I.astype(np.int32), r2r=M)
        if name == "V2s":  # R2 alone: rank of the gold among the candidates that carry reviews (gold in the list)
            g = (I == gold_v[:, None])
            ok = g.any(1)
            gs = np.where(g, M, np.nan)[ok]
            rank = (np.nan_to_num(M[ok], nan=-np.inf) > np.nanmax(gs, 1, keepdims=True)).sum(1)
            metrics["V2s_r2r_alone"] = {"n_queries_gold_in_list": int(ok.sum()), "recall@1": round(float(np.mean(rank < 1)), 4),
                                        "recall@10": round(float(np.mean(rank < 10)), 4)}
            print(f"[{exp_id}] V2* R2 alone among candidates with reviews: {metrics['V2s_r2r_alone']}", flush=True)
    env = {"device": str(device), "torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform()}
    save_result(exp_id, vars(args) | {"lists": [vname, tname], "weights": str(ck)}, metrics, smoke=smoke, env=env, history=history,
                timing=timing, runtime_sec=round(time.time() - t0, 1))
    print(f"[{exp_id}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
