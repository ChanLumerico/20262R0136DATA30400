"""Pilot: two open-weight Qwen3 models as extra stack features, zero-shot (no training on our data).

  rerank  QR0  Qwen/Qwen3-Reranker-0.6B judges each (reviews, item) pair with the yes/no prompt of its model card;
               the feature is the log-odds logit(yes) - logit(no) of the next token. Pilot on --n val queries
               (seed-42 sample) x the top --depth first-stage candidates.
  embed   QE0  Qwen/Qwen3-Embedding-0.6B: cosine of the query embedding (instruction + reviews) and the item
               embedding (last-token pooling, L2-normalized) for every val top-100 candidate (all 2,000 queries).

Both compare, on the same queries and candidates, the 2-fold LTR stack of src.stack (first stage + M4 + M5) with and
without the new feature. The gate for a test pass is the one used for M5/M6 (GATE_MIN = +0.005 on 2-fold val R@10).
Fine-tuning data of both models (arXiv 2506.05176, Table 6): MS MARCO, NQ, HotpotQA, NLI, DuReader, T2-Ranking,
SimCLUE, MIRACL, MLDR, Mr.TyDi, Multi-CPR, CodeSearchNet "etc." + synthetic data; no Amazon set is named.
Prints and stores aggregates only (no review text).

Usage:
  python -m src.qwen_pilot rerank --n 500 --depth 30   -> results/QR0_pilot.json, results/cands/QR0_pilot_val.npz
  python -m src.qwen_pilot embed                       -> results/QE0_pilot.json, results/cands/QE0_val.npz
"""
import argparse
import time
from math import comb

import numpy as np
import torch

from src.common import RESULTS_DIR, load_all, save_result, set_seed
from src.dense import doc_text, get_device, review_texts
from src.metrics import gold_ranks, summarize
from src.stack import GATE_MIN, VAL_FIRST, cross_fit
from src.transductive import rerank, val_cands

RERANKER = "Qwen/Qwen3-Reranker-0.6B"
EMBEDDER = "Qwen/Qwen3-Embedding-0.6B"
CES = ("M4k100_ce", "M5k100_ce")
TASK = "Given five customer reviews of one product, find the product listing that the reviews were written about"
PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct "
          "provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


FP32 = False  # set by --dtype fp32


def model_dtype(device):
    if FP32 or device.type == "cpu":
        return torch.float32
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float16


def balanced(tok, texts: list, budget: int) -> str:
    """Reviews cut to a shared token budget (every review keeps its head; short ones pass their share on), as text."""
    ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    ids = [x for x in ids if x]
    alloc, left = [0] * len(ids), budget
    for k, i in enumerate(sorted(range(len(ids)), key=lambda j: len(ids[j]))):
        alloc[i] = min(len(ids[i]), left // (len(ids) - k))
        left -= alloc[i]
    return "\n".join(f"Review {k + 1}: " + tok.decode(x[:a]) for k, (x, a) in enumerate(zip(ids, alloc)))


def cut(tok, text: str, budget: int) -> str:
    return tok.decode(tok(text, add_special_tokens=False)["input_ids"][:budget])


def load_val():
    catalog, train, _, _ = load_all()
    vi, vs, vg = val_cands(VAL_FIRST)
    I, S = vi[:, :100], vs[:, :100]
    ds = [np.load(RESULTS_DIR / "cands" / f"{c}_val.npz") for c in CES]
    qids = ds[0]["query_ids"].tolist()
    for c, d in zip(CES, ds):
        assert (d["item_idx"] == I).all(), f"{c} val list differs from {VAL_FIRST}"
    by_id = {q["query_id"]: q for q in train}
    return catalog, [by_id[q] for q in qids], I, S, [d["ce"].astype(np.float64) for d in ds], vg


def sign_test(a, b):
    up, dn = int((a & ~b).sum()), int((~a & b).sum())
    n = up + dn
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(up, dn) + 1)) / 2 ** n) if n else 1.0
    return {"only_with": up, "only_without": dn, "p_two_sided": round(p, 4)}


def compare(I, S, Cs, F, vg, name):
    """R@10 of the 2-fold stack with and without feature F on the given candidate lists."""
    r = gold_ranks(I, vg)

    def hits(score):
        g = gold_ranks(rerank(I, score), vg)
        return (g >= 0) & (g < 10)
    h_wo = hits(cross_fit(S, Cs, r)[0])
    st_w, w_w = cross_fit(S, Cs + [F], r)
    h_w = hits(st_w)
    out = {"n_queries": len(r), "gold_in_list": round(float((r >= 0).mean()), 4),
           "first_stage": summarize(r, ks=(1, 10))["recall@10"],
           **{f"{c}_alone": summarize(gold_ranks(rerank(I, C), vg), ks=(10,))["recall@10"] for c, C in zip(CES, Cs)},
           f"{name}_alone": summarize(gold_ranks(rerank(I, F), vg), ks=(10,))["recall@10"],
           "stack_without": round(float(h_wo.mean()), 4), "stack_with": round(float(h_w.mean()), 4),
           "fold_weights_with": w_w, "discordant": sign_test(h_w, h_wo)}
    out["gain"] = round(out["stack_with"] - out["stack_without"], 4)
    out["passes_gate_min"] = out["gain"] >= GATE_MIN
    return out


@torch.no_grad()
def stage_rerank(args, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    catalog, queries, I, S, Cs, vg = load_val()
    sub = np.sort(np.random.default_rng(42).permutation(len(queries))[:args.n])
    I, S, Cs, vg = I[sub, :args.depth], S[sub, :args.depth], [C[sub, :args.depth] for C in Cs], vg[sub]
    tok = AutoTokenizer.from_pretrained(RERANKER, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(RERANKER, dtype=model_dtype(device)).to(device).eval()
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    qtext = [balanced(tok, review_texts(queries[k]), args.query_budget) for k in sub]
    items = np.unique(I)
    dtext = {int(i): cut(tok, doc_text(catalog[i]), args.doc_budget) for i in items}
    pairs = [(a, b) for a in range(len(sub)) for b in range(I.shape[1])]
    texts = [PREFIX + f"<Instruct>: {TASK}\n<Query>: {qtext[a]}\n<Document>: {dtext[int(I[a, b])]}" + SUFFIX for a, b in pairs]
    lens = [len(t) for t in texts]
    order = np.argsort(lens)[::-1]
    F = np.zeros(I.shape, np.float64)
    t0 = time.time()
    for s in range(0, len(order), args.batch_size):
        idx = order[s:s + args.batch_size]
        enc = tok([texts[i] for i in idx], padding=True, return_tensors="pt").to(device)
        logits = model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()  # last position only, no KV cache: saves memory
        lo = (logits[:, yes] - logits[:, no]).cpu().numpy()
        assert np.isfinite(lo).all(), "non-finite reranker logits (try --dtype fp32)"
        for i, v in zip(idx, lo):
            F[pairs[i]] = v
        if (s // args.batch_size) % 50 == 0:
            el = time.time() - t0
            print(f"  [rerank] {s + len(idx):,}/{len(order):,} pairs ({el:.0f}s, {(s + len(idx)) / max(el, 1e-9):.1f} pairs/s)", flush=True)
    sec = time.time() - t0
    m = compare(I, S, Cs, F, vg, "QR0")
    m["timing"] = {"pairs": len(pairs), "sec": round(sec, 1), "pairs_per_sec": round(len(pairs) / sec, 2),
                   "mean_tokens": round(float(np.mean([len(x) for x in tok(texts[:512])["input_ids"]])), 1)}
    (RESULTS_DIR / "cands").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RESULTS_DIR / "cands" / "QR0_pilot_val.npz", query_ids=np.array([queries[k]["query_id"] for k in sub]),
                        item_idx=I.astype(np.int32), ce=F.astype(np.float32))
    save_result("QR0_pilot", {"model": RERANKER, "task": TASK, "n": args.n, "depth": args.depth, "query_budget": args.query_budget,
                              "doc_budget": args.doc_budget, "dtype": str(model_dtype(device)), "device": str(device)}, m)
    print({k: v for k, v in m.items() if k != "fold_weights_with"})


def last_token(hidden, mask):
    # left padding: the last position holds the final token of every row
    return hidden[:, -1] if bool(mask[:, -1].all()) else hidden[torch.arange(hidden.shape[0]), mask.sum(1) - 1]


@torch.no_grad()
def encode(model, tok, texts: list, device, batch: int, label: str) -> np.ndarray:
    order = np.argsort([len(t) for t in texts])[::-1]
    out = np.zeros((len(texts), model.config.hidden_size), np.float32)
    t0 = time.time()
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        enc = tok([texts[i] for i in idx], padding=True, return_tensors="pt").to(device)
        h = last_token(model(**enc, use_cache=False).last_hidden_state, enc["attention_mask"]).float()
        out[idx] = torch.nn.functional.normalize(h, dim=-1).cpu().numpy()
        if (s // batch) % 100 == 0:
            el = time.time() - t0
            print(f"  [{label}] {s + len(idx):,}/{len(texts):,} ({el:.0f}s, {(s + len(idx)) / max(el, 1e-9):.1f}/s)", flush=True)
    assert np.isfinite(out).all(), f"non-finite {label} embeddings (try --dtype fp32)"
    return out, time.time() - t0


def stage_embed(args, device):
    from transformers import AutoModel, AutoTokenizer
    catalog, queries, I, S, Cs, vg = load_val()
    tok = AutoTokenizer.from_pretrained(EMBEDDER, padding_side="left")
    model = AutoModel.from_pretrained(EMBEDDER, dtype=model_dtype(device)).to(device).eval()
    items = np.unique(I)
    qv, qsec = encode(model, tok, [f"Instruct: {TASK}\nQuery:" + balanced(tok, review_texts(q), args.query_budget) for q in queries],
                      device, args.batch_size, "queries")
    dv, dsec = encode(model, tok, [cut(tok, doc_text(catalog[i]), args.doc_budget) for i in items],
                      device, args.batch_size, "items")
    pos = np.searchsorted(items, I)
    F = np.einsum("qd,qkd->qk", qv, dv[pos]).astype(np.float64)
    m = compare(I, S, Cs, F, vg, "QE0")
    m["timing"] = {"queries": len(queries), "query_sec": round(qsec, 1), "items": len(items), "item_sec": round(dsec, 1)}
    (RESULTS_DIR / "cands").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RESULTS_DIR / "cands" / "QE0_val.npz", query_ids=np.array([q["query_id"] for q in queries]),
                        item_idx=I.astype(np.int32), ce=F.astype(np.float32))
    save_result("QE0_pilot", {"model": EMBEDDER, "task": TASK, "query_budget": args.query_budget, "doc_budget": args.doc_budget,
                              "dtype": str(model_dtype(device)), "device": str(device)}, m)
    print({k: v for k, v in m.items() if k != "fold_weights_with"})


def main():
    set_seed(42)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("rerank", "embed"))
    ap.add_argument("--n", type=int, default=500, help="rerank: val queries in the pilot")
    ap.add_argument("--depth", type=int, default=30, help="rerank: first-stage candidates per query")
    ap.add_argument("--query-budget", type=int, default=400, help="tokens shared by the 5 reviews")
    ap.add_argument("--doc-budget", type=int, default=320, help="tokens of the item text")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", choices=("auto", "fp32"), default="auto", help="auto: bf16/fp16 on CUDA, fp16 on MPS, fp32 on CPU")
    args = ap.parse_args()
    global FP32
    FP32 = args.dtype == "fp32"
    device = get_device(args.device)
    print(f"[qwen_pilot] {args.stage} device={device} dtype={model_dtype(device)}", flush=True)
    (stage_rerank if args.stage == "rerank" else stage_embed)(args, device)


if __name__ == "__main__":
    main()
