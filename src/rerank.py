"""Cross-encoder re-ranker (experiments M2, M4, M4k100, M5, M6, Q1).

The bi-encoder (B3) encodes the 5 reviews and an item separately and compares two vectors. A cross-encoder reads both
in one sequence, [CLS] reviews [SEP] item [SEP], so every review token can attend to every item token (monoBERT,
Nogueira & Cho 2019). It is too slow for 50,000 items, so it re-orders the top candidates of the first stage.

Input: the 5 reviews share --query-budget tokens, split evenly (a short review hands its unused share to the others),
so the head of every review is kept. Joining them in order instead would drop the later reviews of long queries
entirely (34.6% of the test queries exceed 512 word pieces; note 16). The item text (title | store | features |
description) fills the rest of --max-len.
Training: softmax cross-entropy over 1 gold + (--group - 1) negatives per query (localized contrastive estimation,
Gao et al. 2021). Negatives are re-sampled every epoch from the union of the B3 and BM25 top-50 of the query (gold
removed). Model: BertForSequenceClassification with one output logit, or (Q1) Qwen3-Reranker, a decoder LLM whose
logit is logit(yes) - logit(no) of the next token after its yes/no relevance prompt (QwenCE, QwenPieces); the same
loss, sampling, epoch rule and scoring code apply to both.

Stages:
  negatives  B3 and BM25 top-50 of every train-split query -> cache/M2_negatives.npz (outputs/smoke/ for --limit)
  run        train a cross-encoder from --init, then score candidate lists:
               val   top --val-depth of the C1 val fusion (dense + BM25) for --val-limit random val queries
               test  top --test-depth of the best test ranking (T1, CSLS -> capacity Sinkhorn)
             -> results/<exp>.json, results/cands/<exp>_{val,test}.npz (candidates in first-stage order + logits),
                submissions/<exp>.csv (test re-ranked by the cross-encoder alone)
             --epoch-select val (M4): after every epoch the val candidates are scored and the epoch with the highest
             val R@10 of the 2-fold LTR stack (first-stage score + cross-encoder, src.stack.cross_fit) is kept; on ties
             the earlier epoch. The rule is fixed in code before the run (EPOCH_RULE).
  extend     (M4k100, M5) no training: the saved weights of --exp-id score ranks [stored depth, --depth) of the same val
             and test lists; the logits are appended to the stored ones -> results/cands/<out-id>_{val,test}.npz,
             results/<out-id>.json. A split without stored logits (run --no-test) is scored from rank 1. A sample of
             stored val pairs is re-scored first and must match (--check-tol).
  pick       initialization rule of the full run, fixed before the pilots ran -> results/M2_pilot.json:
             the pilot with the higher cross-encoder val R@10 wins; within PILOT_TIE, bert-base-uncased (the
             monoBERT initialization, and independent of B3's own errors)
Usage (the AWS notebook runs these):
  python -m src.rerank negatives --dense-exp B3_ft_msmarco_listwise
  python -m src.rerank run --exp-id M2p_bert --init bert-base-uncased --train-limit 2000 --val-limit 1000 --val-depth 30 --no-test --no-save
  python -m src.rerank run --exp-id M2p_b3 --init checkpoints/B3_ft_msmarco_listwise/epoch_3 (same options)
  python -m src.rerank pick
  python -m src.rerank run --exp-id M2_ce --init auto
  python -m src.rerank run --exp-id M4_ce --init bert-base-uncased --epochs 3 --epoch-select val --test-depth 50
  python -m src.rerank extend --exp-id M4_ce --out-id M4k100_ce --depth 100
  python -m src.rerank run --exp-id M5_ce --init google-bert/bert-large-uncased --epochs 2 --epoch-select val --val-depth 100 --no-test --micro-queries 1
  python -m src.rerank extend --exp-id M5_ce --out-id M5k100_ce --depth 100   (only if the gate in src.stack passes)
  python -m src.rerank run --exp-id Q1_ce --init Qwen/Qwen3-Reranker-0.6B --max-len 768 --query-budget 384 --lr 1e-5 --epochs 2 \
      --epoch-select val --val-depth 100 --no-test --micro-queries 2 --score-batch-size 64 --compile on --amp-dtype fp16 --score-half on
                                                                                               (Q1 on CUDA, see QwenCE)
Smoke test (tiny random model, no download; a tiny dense experiment provides the "B3" negatives):
  python -m src.dense --model tiny-random --mode train --limit 64 --epochs 1 --batch-size 16 --exp-id smoke_m2_dense
  python -m src.rerank negatives --dense-exp smoke_m2_dense --limit 64
  python -m src.rerank run --exp-id smoke_m2 --init tiny-random --limit 64 --max-len 128 --query-budget 64
"""
import argparse
import copy
import json
import math
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from src.ckpt import CKPT_DIR
from src.common import CACHE_DIR, RESULTS_DIR, ROOT, SMOKE_DIR, SUBMISSION_DIR, TOP_K, load_all, load_split, save_result, set_seed, write_submission
from src.dense import TINY, amp_dtype, autocast, build_tiny, doc_text, get_device, make_scaler, review_texts
from src.metrics import gold_ranks, summarize

VAL_CANDS = "C1_B3_alpha0.2_val"
TEST_CANDS = "T1_test_C2_B3_a0.2_w0.3_t4_csls_sinkhorn"
NEG_DEPTH = 50
PILOT_IDS = ("M2p_bert", "M2p_b3")
PILOT_TIE = 0.01
QWEN_TASK = "Given five customer reviews of one product, find the product listing that the reviews were written about"
QWEN_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct "
               "provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
EPOCH_RULE = ("after every epoch, score the val candidates; keep the epoch with the highest val R@10 of the 2-fold LTR stack "
              "(first-stage score + cross-encoder logit, src.stack.cross_fit); on ties the earlier epoch")


# ----------------------------------------------------------------------------- inputs
class Pieces:
    """Token ids (no special tokens) of reviews and items, and the pair layout [CLS] q [SEP] d [SEP]."""

    def __init__(self, tok, max_len: int, query_budget: int):
        self.tok, self.max_len, self.query_budget = tok, max_len, query_budget
        self.cls, self.sep, self.pad = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
        bar = tok.convert_tokens_to_ids("|")
        self.bar = bar if bar is not None and bar != tok.unk_token_id else self.sep
        self.Q, self.D = {}, {}

    def encode(self, texts: list, max_tokens: int) -> list:
        out = []
        for s in range(0, len(texts), 2048):
            ids = self.tok(texts[s:s + 2048], add_special_tokens=False, truncation=True, max_length=max_tokens)["input_ids"]
            out += [np.asarray(x, np.int32) for x in ids]
        return out

    def add_queries(self, queries: list):
        new = [q for q in queries if q["query_id"] not in self.Q]
        flat = self.encode([t for q in new for t in review_texts(q)], self.query_budget)
        k = 0
        for q in new:
            n = len(q["reviews"])
            self.Q[q["query_id"]] = self.join(flat[k:k + n])
            k += n

    def join(self, reviews: list) -> np.ndarray:
        """Balanced truncation: every review keeps its head; short reviews hand their unused share to the others."""
        parts = [r for r in reviews if len(r)]
        if not parts:
            return np.zeros(0, np.int32)
        alloc, left = [0] * len(parts), max(len(parts), self.query_budget - (len(parts) - 1))
        for k, i in enumerate(sorted(range(len(parts)), key=lambda j: len(parts[j]))):
            alloc[i] = min(len(parts[i]), left // (len(parts) - k))
            left -= alloc[i]
        out = []
        for k, (r, a) in enumerate(zip(parts, alloc)):
            if k:
                out.append(np.array([self.bar], np.int32))
            out.append(r[:a])
        return np.concatenate(out)

    def add_items(self, catalog: list, items):
        new = sorted(set(int(i) for i in items) - set(self.D))
        for i, ids in zip(new, self.encode([doc_text(catalog[i]) for i in new], self.max_len - 3)):
            self.D[i] = ids

    def length(self, qid, item) -> int:
        return min(self.max_len, len(self.Q[qid]) + len(self.D[item]) + 3)

    def batch(self, pairs: list, device) -> dict:
        seqs, cut = [], []
        for qid, item in pairs:
            q = self.Q[qid]
            d = self.D[item][:self.max_len - 3 - len(q)]
            seqs.append(np.concatenate(([self.cls], q, [self.sep], d, [self.sep])))
            cut.append(len(q) + 2)
        L = max(len(s) for s in seqs)
        ids = np.full((len(seqs), L), self.pad, np.int64)
        tt, am = np.zeros_like(ids), np.zeros_like(ids)
        for r, (s, c) in enumerate(zip(seqs, cut)):
            ids[r, :len(s)], am[r, :len(s)], tt[r, c:len(s)] = s, 1, 1
        return {"input_ids": torch.from_numpy(ids).to(device), "token_type_ids": torch.from_numpy(tt).to(device),
                "attention_mask": torch.from_numpy(am).to(device)}


class QwenPieces(Pieces):
    """The same review and item token ids, laid out in the Qwen3-Reranker prompt (model card format):
    system + "<Instruct>: task <Query>: reviews <Document>: item" + assistant header. Rows are left-padded so that the
    last position of every row is the prompt's final token, whose next-token logits give the score."""

    def __init__(self, tok, max_len: int, query_budget: int):
        self.tok, self.max_len, self.query_budget, self.pad = tok, max_len, query_budget, tok.pad_token_id

        def ids(s):
            return np.asarray(tok(s, add_special_tokens=False)["input_ids"], np.int32)
        self.head, self.mid, self.tail = ids(QWEN_PREFIX + f"<Instruct>: {QWEN_TASK}\n<Query>: "), ids("\n<Document>: "), ids(QWEN_SUFFIX)
        self.bar = int(ids("\n")[0])  # review separator
        self.extra = len(self.head) + len(self.mid) + len(self.tail)
        self.Q, self.D = {}, {}

    def add_items(self, catalog: list, items):
        new = sorted(set(int(i) for i in items) - set(self.D))
        for i, ids in zip(new, self.encode([doc_text(catalog[i]) for i in new], self.max_len - self.extra)):
            self.D[i] = ids

    def length(self, qid, item) -> int:
        return min(self.max_len, len(self.Q[qid]) + len(self.D[item]) + self.extra)

    def batch(self, pairs: list, device) -> dict:
        seqs = []
        for qid, item in pairs:
            q = self.Q[qid]
            seqs.append(np.concatenate((self.head, q, self.mid, self.D[item][:self.max_len - self.extra - len(q)], self.tail)))
        L = max(len(s) for s in seqs)
        ids = np.full((len(seqs), L), self.pad, np.int64)
        am = np.zeros_like(ids)
        for r, s in enumerate(seqs):
            ids[r, L - len(s):], am[r, L - len(s):] = s, 1
        return {"input_ids": torch.from_numpy(ids).to(device), "attention_mask": torch.from_numpy(am).to(device)}


class QwenCE(torch.nn.Module):
    """Qwen3-Reranker used as a cross-encoder with one logit: logit(yes) - logit(no) of the next token (the log-odds
    behind the model card's relevance probability). Only the two output-embedding rows of "yes" and "no" are applied
    to the last hidden state, so the full vocabulary projection is never formed. That step runs in float32 even under
    autocast or with bfloat16 weights, as one dot product with (row_yes - row_no): rounding the two large logits to
    bfloat16 before the subtraction moved the score by up to 0.19 between batches (CUDA smoke test)."""

    def __init__(self, lm, tok):
        super().__init__()
        self.lm = lm
        self.lm.config.use_cache = False
        yes_no = [tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")]
        self.register_buffer("yes_no", torch.tensor(yes_no, dtype=torch.long), persistent=False)

    def forward(self, input_ids, attention_mask):
        h = self.lm.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, -1]
        w = self.lm.lm_head.weight[self.yes_no].float()
        with torch.autocast(h.device.type, enabled=False):
            s = h.float() @ (w[0] - w[1])
        return SimpleNamespace(logits=s.unsqueeze(1))

    def gradient_checkpointing_enable(self):
        self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def save_pretrained(self, path):
        self.lm.save_pretrained(path)


def is_qwen(init: str) -> bool:
    if "qwen" in init.lower():
        return True
    cfg = Path(str(ROOT / init) if (ROOT / init).exists() else init) / "config.json"
    return cfg.exists() and json.loads(cfg.read_text()).get("model_type", "").startswith("qwen")


def make_pieces(init: str, tok, max_len: int, query_budget: int) -> Pieces:
    return (QwenPieces if init != TINY and is_qwen(init) else Pieces)(tok, max_len, query_budget)


def load_model(init: str, tiny_texts: list):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, BertForSequenceClassification
    if init == TINY:
        tok, base = build_tiny(tiny_texts)
        cfg = base.config
        cfg.num_labels = 1
        return tok, BertForSequenceClassification(cfg)
    path = str(ROOT / init) if (ROOT / init).exists() else init
    if is_qwen(init):
        from transformers import AutoModelForCausalLM
        tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        return tok, QwenCE(AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32), tok)
    return AutoTokenizer.from_pretrained(path), AutoModelForSequenceClassification.from_pretrained(path, num_labels=1)


# ----------------------------------------------------------------------------- training and scoring
def compiled(model, args):
    """--compile on: torch.compile (fuses the element-wise ops; about 1.6x faster training and 1.8x faster scoring for
    Qwen3-Reranker-0.6B on an A40). The weights stay in `model`, so saving and state_dict() are unchanged."""
    if getattr(args, "compile", None) != "on":
        return model
    import torch._dynamo
    cfg = torch._dynamo.config
    name = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
    setattr(cfg, name, max(getattr(cfg, name), 64))  # sequence length and batch size vary between batches
    return torch.compile(model)


def half_dtype(args):
    """--amp-dtype: the autocast dtype; None = the default of src.dense.amp_dtype (bfloat16 on CUDA). Qwen3-Reranker
    needs float16 on CUDA: with bfloat16 its scores correlate only 0.956 with float32 (top-10 overlap 0.78 on 1,000
    val pairs), with float16 0.99999 (CUDA check, 2026-12-13); the model card also runs it in float16."""
    return {"fp16": torch.float16, "bf16": torch.bfloat16}.get(getattr(args, "amp_dtype", None))


def train_ce(model, P: Pieces, qids: list, gold: np.ndarray, pools: list, args, device, amp, on_epoch_end=None) -> list:
    model.to(device)
    if args.grad_ckpt == "on":
        model.gradient_checkpointing_enable()
    fwd = compiled(model, args)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    n, G = len(qids), args.group
    steps_per_epoch = math.ceil(n / args.queries_per_step)
    total = steps_per_epoch * args.epochs
    warm = int(args.warmup * total)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    hd = half_dtype(args)
    scaler = make_scaler(device, amp, hd)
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
                    pool = pools[j]
                    neg = rng.choice(pool, size=G - 1, replace=len(pool) < G - 1)
                    pairs += [(qids[j], int(gold[j]))] + [(qids[j], int(d)) for d in neg]
                with autocast(device, amp, hd):
                    logits = fwd(**P.batch(pairs, device)).logits.view(len(qs), G).float()
                loss = F.cross_entropy(logits, torch.zeros(len(qs), dtype=torch.long, device=device)) * len(qs) / len(block)
                scaler.scale(loss).backward()
                step_loss += loss.item()
                n_seq += len(pairs)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += step_loss
            if step % 50 == 0:
                el = time.time() - te
                print(f"  epoch {epoch} step {step}/{steps_per_epoch} loss {step_loss:.4f} ({el:.0f}s, {n_seq / max(el, 1e-9):.0f} seq/s)", flush=True)
        sec = time.time() - te
        history.append({"epoch": epoch, "train_loss": round(run_loss / max(1, steps_per_epoch), 4), "train_sec": round(sec, 1),
                        "train_seq_per_sec": round(n_seq / max(sec, 1e-9), 1)})
        print(f"  epoch {epoch} done: loss {history[-1]['train_loss']} in {sec:.0f}s", flush=True)
        if on_epoch_end is not None:
            history[-1].update(on_epoch_end(epoch))
    return history


@torch.no_grad()
def score(model, P: Pieces, pairs: list, args, device, amp, label: str):
    """Logit of every (query, item) pair, longest pairs first. --score-half on (CUDA with AMP only): a copy of the
    weights in the autocast dtype instead of autocast over float32 weights (1.2x faster for Qwen3-Reranker-0.6B on
    an A40)."""
    model.to(device)
    model.eval()
    net, hd = model, half_dtype(args)
    if getattr(args, "score_half", None) == "on" and device.type == "cuda" and amp:
        net, amp = copy.deepcopy(model).to(hd or amp_dtype(device)), False
    net = compiled(net, args)
    order = np.argsort([-P.length(q, d) for q, d in pairs], kind="stable")
    out = np.empty(len(pairs), np.float32)
    t, bs = time.time(), args.score_batch_size
    for b, s in enumerate(range(0, len(pairs), bs)):
        idx = order[s:s + bs]
        with autocast(device, amp, hd):
            out[idx] = net(**P.batch([pairs[i] for i in idx], device)).logits.view(-1).float().cpu().numpy()
        if b % 200 == 0:
            el = time.time() - t
            print(f"  [{label}] {s + len(idx):,}/{len(pairs):,} pairs ({el:.0f}s, {(s + len(idx)) / max(el, 1e-9):.0f} pairs/s)", flush=True)
    del net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    sec = time.time() - t
    return out, {"pairs": len(pairs), "sec": round(sec, 1), "pairs_per_sec": round(len(pairs) / max(sec, 1e-9), 1)}


def rerank(cand: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.take_along_axis(cand, np.argsort(-s, axis=1, kind="stable"), 1)


# ----------------------------------------------------------------------------- stages
def negatives_path(smoke: bool):
    return (SMOKE_DIR if smoke else CACHE_DIR) / "M2_negatives.npz"


def train_split(train: list, limit):
    val_ids = load_split()
    pos = [p for p, q in enumerate(train) if q["query_id"] not in val_ids]
    return pos[:limit] if limit else pos


def stage_negatives(args):
    from src.dense_review import build_runner, dense_config
    from src.exp_a7 import BASE
    from src.lexical import LexicalRetriever, Workspace, topk
    smoke, t0 = args.limit is not None, time.time()
    catalog, train, _, _ = load_all()
    index = {c["item_id"]: k for k, c in enumerate(catalog)}
    pos = train_split(train, args.limit)
    tr = [train[p] for p in pos]
    gold = np.array([index[q["item_id"]] for q in tr])

    ws = Workspace(train_reviews=True)
    bm25 = LexicalRetriever(ws.corpus, BASE)
    rows = np.concatenate([np.arange(5 * p, 5 * p + 5) for p in pos])
    bm = np.concatenate([topk(bm25.score_block(ws.R_train[rows[s * 5:(s + 256) * 5]]), NEG_DEPTH + 1)[0]
                         for s in range(0, len(pos), 256)])
    print(f"[negatives] BM25 top-{NEG_DEPTH + 1} for {len(pos):,} train-split queries ({time.time() - t0:.0f}s)", flush=True)

    cfg = dense_config(args.dense_exp, smoke)
    runner, epoch = build_runner(args.dense_exp, cfg, argparse.Namespace(encode_batch_size=None, device=args.device, amp=args.amp), catalog)
    D = runner.encode_docs([doc_text(c) for c in catalog])
    b3 = runner.search(runner.encode_queries(tr), D, NEG_DEPTH + 1)[0]
    print(f"[negatives] {args.dense_exp} (epoch {epoch}) top-{NEG_DEPTH + 1} ({time.time() - t0:.0f}s)", flush=True)

    def drop_gold(I):
        return np.stack([row[row != g][:NEG_DEPTH] for row, g in zip(I, gold)]).astype(np.int32)
    b3, bm = drop_gold(b3), drop_gold(bm)
    path = negatives_path(smoke)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, query_ids=np.array([q["query_id"] for q in tr]), gold=gold.astype(np.int32), b3=b3, bm25=bm)
    overlap = float(np.mean([len(set(a) & set(b)) for a, b in zip(b3, bm)]) / NEG_DEPTH)
    print(f"[negatives] saved {path} ({time.time() - t0:.0f}s); B3/BM25 top-{NEG_DEPTH} overlap {overlap:.3f}")


def find_result(exp: str, smoke: bool) -> dict:
    for d in ((SMOKE_DIR, RESULTS_DIR) if smoke else (RESULTS_DIR,)):
        p = d / f"{exp}.json"
        if p.exists():
            return json.loads(p.read_text())
    raise FileNotFoundError(f"{exp}.json not found")


def stage_pick(args):
    smoke = args.limit is not None
    ids = args.ids.split(",")
    res = {i: find_result(i, smoke) for i in ids}
    r10 = {i: res[i]["metrics"]["val"]["ce"]["recall@10"] for i in ids}
    bert = next((i for i in ids if i.endswith("_bert")), ids[0])
    best = max(ids, key=lambda i: r10[i])
    chosen = bert if r10[best] - r10[bert] < PILOT_TIE else best
    rec = {"pilots": {i: {"init": res[i]["config"]["init"], "val_ce_recall@10": r10[i], "val_base_recall@10": res[i]["metrics"]["val"]["base"]["recall@10"],
                          "n_val": res[i]["metrics"]["val"]["n_queries"]} for i in ids},
           "rule": f"higher cross-encoder val R@10 wins; if it beats the bert-base-uncased pilot by less than {PILOT_TIE}, bert-base-uncased",
           "chosen": chosen, "chosen_init": res[chosen]["config"]["init"]}
    out = (SMOKE_DIR if smoke else RESULTS_DIR) / "M2_pilot.json"
    out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


def stage_run(args):
    smoke, t0 = args.limit is not None, time.time()
    args.compile, args.score_half, args.amp_dtype = args.compile or "off", args.score_half or "off", args.amp_dtype or "auto"
    out_dir = SMOKE_DIR if smoke else RESULTS_DIR
    init = args.init
    if init == "auto":
        init = json.loads(((SMOKE_DIR if smoke else RESULTS_DIR) / "M2_pilot.json").read_text())["chosen_init"]
    catalog, train, test, _ = load_all()
    index = {c["item_id"]: k for k, c in enumerate(catalog)}
    by_id = {q["query_id"]: q for q in train}
    device = get_device(args.device)
    amp = args.amp == "on" or (args.amp == "auto" and device.type == "cuda")
    tok, model = load_model(init, [c.get("title") or "" for c in catalog])
    P = make_pieces(init, tok, args.max_len, args.query_budget)
    env = {"device": str(device), "amp": amp, "torch": torch.__version__, "python": platform.python_version(),
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}

    # training data: train-split queries, gold, negative pools
    neg = np.load(negatives_path(smoke))
    qids = neg["query_ids"].tolist()
    sel = np.arange(len(qids))
    if args.train_limit:
        sel = np.sort(np.random.default_rng(42).permutation(len(qids))[:args.train_limit])
    qids = [qids[i] for i in sel]
    gold = neg["gold"][sel]
    pools = [np.unique(np.concatenate((a, b))) for a, b in zip(neg["b3"][sel], neg["bm25"][sel])]
    P.add_queries([by_id[q] for q in qids])
    P.add_items(catalog, np.concatenate([gold] + pools))
    print(f"[{args.exp_id}] init={init} device={device} amp={amp} train={len(qids):,} group={args.group} "
          f"max_len={args.max_len} query_budget={args.query_budget} ({time.time() - t0:.0f}s)", flush=True)

    # val: C1 fused candidates, a fixed random subset of val queries (prepared first so that every epoch can be scored)
    d = np.load(RESULTS_DIR / "cands" / f"{VAL_CANDS}.npz")
    vq, vc = d["query_ids"].tolist(), d["item_idx"][:, :args.val_depth].astype(np.int64)
    vs = d["scores"][:, :args.val_depth].astype(np.float64)
    keep = np.arange(len(vq))
    if smoke:
        keep = keep[:args.limit]
    elif args.val_limit and args.val_limit < len(vq):
        keep = np.sort(np.random.default_rng(42).permutation(len(vq))[:args.val_limit])
    vq, vc, vs = [vq[i] for i in keep], vc[keep], vs[keep]
    vg = np.array([index[by_id[q]["item_id"]] for q in vq])
    P.add_queries([by_id[q] for q in vq])
    P.add_items(catalog, vc.ravel())
    val_pairs = [(q, int(i)) for q, row in zip(vq, vc) for i in row]
    ks = sorted({1, 10, args.val_depth})

    def eval_val():
        s, t = score(model, P, val_pairs, args, device, amp, "val")
        s = s.reshape(vc.shape)
        r = gold_ranks(vc, vg)
        m = {"candidates": f"{VAL_CANDS} top-{args.val_depth}", "n_queries": len(vq),
             "base": summarize(r, ks=ks), "ce": summarize(gold_ranks(rerank(vc, s), vg), ks=ks)}
        if (r >= 0).sum() >= 10:  # the stack that the final submission uses (weights fitted out of fold)
            from src.stack import cross_fit
            m["stack_2fold"] = summarize(gold_ranks(rerank(vc, cross_fit(vs, s.astype(np.float64), r)[0]), vg), ks=ks)
        return s, t, m

    metrics, timing, extra = {}, {}, {}
    best = {"key": -1.0}

    def on_epoch_end(epoch):
        s, t, m = eval_val()
        key = m.get("stack_2fold", m["ce"])["recall@10"]
        if key > best["key"]:
            best.update(key=key, epoch=epoch, s=s, t=t, m=m,
                        state={k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()})
        print(f"[{args.exp_id}] epoch {epoch} val R@10: first stage {m['base']['recall@10']:.4f}, cross-encoder {m['ce']['recall@10']:.4f}, "
              f"stack {m.get('stack_2fold', {}).get('recall@10', float('nan')):.4f} (best so far: epoch {best['epoch']})", flush=True)
        return {"val_ce_recall@10": m["ce"]["recall@10"], "val_stack_2fold_recall@10": m.get("stack_2fold", {}).get("recall@10"),
                "val_sec": t["sec"]}

    select = args.epoch_select == "val"
    history = train_ce(model, P, qids, gold, pools, args, device, amp, on_epoch_end if select else None)
    if select:
        if best["epoch"] != args.epochs:
            model.load_state_dict(best["state"])
        s, timing["val"], metrics["val"] = best["s"], best["t"], best["m"]
        extra["selected_epoch"], extra["epoch_rule"] = best["epoch"], EPOCH_RULE
        best.pop("state")
    if not args.no_save:
        out = CKPT_DIR / args.exp_id / "final"
        out.mkdir(parents=True, exist_ok=True)
        if init == TINY:
            torch.save(model.state_dict(), out / "tiny_model.pt")
        else:
            model.save_pretrained(out)
            tok.save_pretrained(out)
    if not select:
        s, timing["val"], metrics["val"] = eval_val()
    (out_dir / "cands").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "cands" / f"{args.exp_id}_val.npz", query_ids=np.array(vq), item_idx=vc.astype(np.int32), ce=s)
    print(f"[{args.exp_id}] val ({len(vq):,} queries, top-{args.val_depth}): R@10 first stage {metrics['val']['base']['recall@10']:.4f} "
          f"-> cross-encoder {metrics['val']['ce']['recall@10']:.4f}", flush=True)

    if not args.no_test:
        d = np.load(RESULTS_DIR / "cands" / f"{TEST_CANDS}.npz")
        pos = {q: i for i, q in enumerate(d["query_ids"].tolist())}
        tq = test[:args.limit] if smoke else test
        tc = d["item_idx"][[pos[q["query_id"]] for q in tq], :args.test_depth].astype(np.int64)
        P.add_queries(tq)
        P.add_items(catalog, tc.ravel())
        s, timing["test"] = score(model, P, [(q["query_id"], int(i)) for q, row in zip(tq, tc) for i in row], args, device, amp, "test")
        s = s.reshape(tc.shape)
        np.savez_compressed(out_dir / "cands" / f"{args.exp_id}_test.npz", query_ids=np.array([q["query_id"] for q in tq]),
                            item_idx=tc.astype(np.int32), ce=s)
        ids = [c["item_id"] for c in catalog]
        new = rerank(tc, s)
        preds = {q["query_id"]: [ids[j] for j in row[:TOP_K]] for q, row in zip(tq, new)}
        path = (SMOKE_DIR / "submissions" if smoke else SUBMISSION_DIR) / f"{args.exp_id}.csv"
        write_submission(preds, tq, set(ids), path)
        extra["submission"] = str(path.relative_to(ROOT))
        extra["test_diagnostics"] = {"candidates": f"{TEST_CANDS} top-{args.test_depth}",
                                     "top1_changed": round(float(np.mean(new[:, 0] != tc[:, 0])), 4),
                                     "top10_overlap": round(float(np.mean([len(set(a[:TOP_K]) & set(b[:TOP_K])) for a, b in zip(new, tc)]) / TOP_K), 4)}
        metrics["kaggle_public_recall@10"] = None
    config = {k: v for k, v in vars(args).items() if k not in ("stage", "ids", "dense_exp")}
    config["init"] = init
    if device.type == "cuda":
        env["gpu_peak_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    save_result(args.exp_id, config, metrics, smoke=smoke, env=env, history=history, timing=timing,
                runtime_sec=round(time.time() - t0, 1), **extra)
    print(f"[{args.exp_id}] done in {time.time() - t0:.0f}s")


def stage_extend(args):
    """Score ranks [D0, --depth) of the same val/test candidate lists with the saved weights of --exp-id, append them
    to its stored top-D0 logits -> results/cands/<out-id>_{val,test}.npz and results/<out-id>.json. No training.
    Before the long test pass, a sample of the stored top-D0 pairs is scored again; the run stops if the reloaded
    weights do not reproduce the stored logits (within --check-tol)."""
    smoke, t0 = args.limit is not None, time.time()
    out_dir = SMOKE_DIR if smoke else RESULTS_DIR
    src_id, out_id = args.exp_id, args.out_id
    root_id = src_id  # an extended experiment (e.g. Q1k100_ce) points to the run that trained the weights (Q1_ce)
    while "source_exp" in find_result(root_id, smoke)["config"]:
        root_id = find_result(root_id, smoke)["config"]["source_exp"]
    rc = find_result(root_id, smoke)["config"]
    val_cands, test_cands = args.val_cands or VAL_CANDS, args.test_cands or TEST_CANDS
    # the weight check below compares logits, so scoring runs as in the run unless overridden
    args.compile = args.compile or rc.get("compile", "off")
    args.score_half, args.amp_dtype = args.score_half or rc.get("score_half", "off"), args.amp_dtype or rc.get("amp_dtype", "auto")
    ckpt = CKPT_DIR / root_id / "final"
    if not ckpt.exists():
        raise SystemExit(f"{ckpt} not found: the weights of {root_id} are needed (they are written by `run` and are not in git)")
    old = {s: np.load(p) for s in ("val", "test") if (p := out_dir / "cands" / f"{src_id}_{s}.npz").exists()}
    if "val" not in old:
        raise SystemExit(f"{src_id}_val.npz not found: the stored val logits are needed for the weight check")
    catalog, train, test, _ = load_all()
    index = {c["item_id"]: k for k, c in enumerate(catalog)}
    by_id = {q["query_id"]: q for q in train}
    test_by_id = {q["query_id"]: q for q in test}
    device = get_device(args.device)
    amp = args.amp == "on" or (args.amp == "auto" and device.type == "cuda")
    if rc["init"] == TINY:
        tok, model = load_model(TINY, [c.get("title") or "" for c in catalog])
        model.load_state_dict(torch.load(ckpt / "tiny_model.pt", map_location="cpu"))
    else:
        tok, model = load_model(str(ckpt), [])
    P = make_pieces(rc["init"], tok, rc["max_len"], rc["query_budget"])
    env = {"device": str(device), "amp": amp, "torch": torch.__version__, "python": platform.python_version(),
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}

    def lists(name, qids):
        d = np.load(RESULTS_DIR / "cands" / f"{name}.npz")
        pos = {q: i for i, q in enumerate(d["query_ids"].tolist())}
        rows = [pos[q] for q in qids]
        if d["item_idx"].shape[1] < args.depth:
            raise SystemExit(f"{name} has only {d['item_idx'].shape[1]} candidates per query")
        return d["item_idx"][rows, :args.depth].astype(np.int64), d["scores"][rows, :args.depth].astype(np.float64)

    vq = old["val"]["query_ids"].tolist()
    if "test" in old:
        tq = old["test"]["query_ids"].tolist()
    else:  # run --no-test: the test list of every query, scored from rank 1
        tq = [q["query_id"] for q in (test[:args.limit] if smoke else test)]
    (vc, vs), (tc, _) = lists(val_cands, vq), lists(test_cands, tq)
    D0 = {s: old[s]["item_idx"].shape[1] if s in old else 0 for s in ("val", "test")}
    assert max(D0.values()) <= args.depth and min(D0.values()) < args.depth, f"stored depths {D0}, requested {args.depth}"
    assert D0["val"] > 0 and (old["val"]["item_idx"] == vc[:, :D0["val"]]).all(), "stored val candidates differ from the val lists"
    assert "test" not in old or (old["test"]["item_idx"] == tc[:, :D0["test"]]).all(), "stored test candidates differ from the test lists"
    vg = np.array([index[by_id[q]["item_id"]] for q in vq])
    P.add_queries([by_id[q] for q in vq] + [test_by_id[q] for q in tq])
    P.add_items(catalog, np.concatenate((vc.ravel(), tc.ravel())))
    todo = {k: f"ranks {D0[k] + 1}-{args.depth}" if D0[k] < args.depth else f"stored top-{args.depth} kept" for k in D0}
    print(f"[{out_id}] weights {ckpt.relative_to(ROOT)}: val {len(vq):,} queries, {todo['val']}; "
          f"test {len(tq):,} queries, {todo['test']} ({time.time() - t0:.0f}s)", flush=True)

    # 1. the reloaded weights must reproduce the stored logits
    nq, nr = min(200, len(vq)), min(5, D0["val"])
    chk, _ = score(model, P, [(q, int(i)) for q, row in zip(vq[:nq], vc[:nq, :nr]) for i in row], args, device, amp, "check")
    ref = old["val"]["ce"][:nq, :nr].ravel()
    diff = np.abs(chk - ref)
    check = {"pairs": int(len(ref)), "max_abs_diff": round(float(diff.max()), 5), "mean_abs_diff": round(float(diff.mean()), 5),
             "logit_std": round(float(ref.std()), 4), "tol": args.check_tol}
    print(f"[{out_id}] check against the stored logits: {check}", flush=True)
    if check["max_abs_diff"] > args.check_tol:
        raise SystemExit(f"the weights in {ckpt} do not reproduce the stored {src_id} logits: {check}")

    # 2. val and test, ranks D0+1..depth (a split already stored at full depth is kept as it is)
    timing = {}

    def extend_split(split, qids, cands):
        d0 = D0[split]
        stored = old[split]["ce"] if split in old else np.zeros((len(qids), 0), np.float32)
        if d0 == args.depth:
            return stored.astype(np.float32)
        s, timing[split] = score(model, P, [(q, int(i)) for q, row in zip(qids, cands[:, d0:]) for i in row], args, device, amp, split)
        return np.concatenate((stored, s.reshape(len(qids), -1)), 1).astype(np.float32)
    (out_dir / "cands").mkdir(parents=True, exist_ok=True)
    ce_v = extend_split("val", vq, vc)  # written before the long test pass, so val can be inspected while test runs
    np.savez_compressed(out_dir / "cands" / f"{out_id}_val.npz", query_ids=np.array(vq), item_idx=vc.astype(np.int32), ce=ce_v)
    print(f"[{out_id}] val written ({time.time() - t0:.0f}s)", flush=True)
    ce_t = extend_split("test", tq, tc)
    np.savez_compressed(out_dir / "cands" / f"{out_id}_test.npz", query_ids=np.array(tq), item_idx=tc.astype(np.int32), ce=ce_t)

    ks = sorted({1, 10, D0["val"], args.depth} - {0})
    r = gold_ranks(vc, vg)
    val = {"candidates": f"{val_cands} top-{args.depth}", "n_queries": len(vq), "base": summarize(r, ks=ks),
           "ce": summarize(gold_ranks(rerank(vc, ce_v), vg), ks=ks)}
    if (r >= 0).sum() >= 10:
        from src.stack import cross_fit
        val["stack_2fold"] = summarize(gold_ranks(rerank(vc, cross_fit(vs, ce_v.astype(np.float64), r)[0]), vg), ks=ks)
    print(f"[{out_id}] val top-{args.depth}: R@10 first stage {val['base']['recall@10']:.4f}, cross-encoder {val['ce']['recall@10']:.4f}, "
          f"stack {val.get('stack_2fold', {}).get('recall@10', float('nan')):.4f}", flush=True)
    config = {"source_exp": src_id, "weights": str(ckpt.relative_to(ROOT)), "selected_epoch": find_result(root_id, smoke).get("selected_epoch"),
              "stored_depth": D0["val"] if D0["val"] == D0["test"] else D0, "depth": args.depth, "max_len": rc["max_len"], "query_budget": rc["query_budget"],
              "val_candidates": val_cands, "test_candidates": test_cands, "score_batch_size": args.score_batch_size,
              "compile": args.compile, "score_half": args.score_half, "amp_dtype": args.amp_dtype}
    if device.type == "cuda":
        env["gpu_peak_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    save_result(out_id, config, {"val": val, "check": check}, smoke=smoke, env=env, timing=timing, runtime_sec=round(time.time() - t0, 1))
    print(f"[{out_id}] done in {time.time() - t0:.0f}s")


def main():
    set_seed(42)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("negatives", "run", "pick", "extend"))
    ap.add_argument("--out-id", default=None, help="extend: experiment id of the merged candidate lists")
    ap.add_argument("--depth", type=int, default=100, help="extend: score the candidate lists down to this rank")
    ap.add_argument("--check-tol", type=float, default=0.1, help="extend: max |logit difference| allowed when re-scoring stored pairs")
    ap.add_argument("--val-cands", default=None, help=f"extend: val candidate lists in results/cands (default {VAL_CANDS})")
    ap.add_argument("--test-cands", default=None, help=f"extend: test candidate lists in results/cands (default {TEST_CANDS})")
    ap.add_argument("--dense-exp", default="B3_ft_msmarco_listwise", help="negatives: bi-encoder experiment for hard negatives")
    ap.add_argument("--ids", default=",".join(PILOT_IDS), help="pick: pilot experiment ids")
    ap.add_argument("--exp-id", default="M2_ce")
    ap.add_argument("--init", default="bert-base-uncased", help=f"HF id, local checkpoint path, '{TINY}', or 'auto' (results/M2_pilot.json)")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--query-budget", type=int, default=320, help="tokens shared by the 5 reviews (balanced truncation)")
    ap.add_argument("--group", type=int, default=8, help="1 gold + group-1 negatives per query")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--epoch-select", choices=("last", "val"), default="last", help="val: score val after every epoch, keep the best (EPOCH_RULE)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--queries-per-step", type=int, default=16)
    ap.add_argument("--micro-queries", type=int, default=2, help="queries per forward pass (gradient accumulation inside a step)")
    ap.add_argument("--grad-ckpt", choices=("on", "off"), default="off")
    ap.add_argument("--train-limit", type=int, default=None, help="random subset of the train-split queries (pilots)")
    ap.add_argument("--val-limit", type=int, default=None, help="random subset of the val queries")
    ap.add_argument("--val-depth", type=int, default=50)
    ap.add_argument("--test-depth", type=int, default=30)
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--no-save", action="store_true", help="do not keep the trained weights (pilots)")
    ap.add_argument("--score-batch-size", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N train-split/val/test queries; outputs to outputs/smoke")
    ap.add_argument("--device", default=None)
    ap.add_argument("--amp", choices=("auto", "on", "off"), default="auto", help="auto: on for CUDA")
    ap.add_argument("--compile", choices=("on", "off"), default=None, help="torch.compile for training and scoring (default off; extend: as in the run)")
    ap.add_argument("--score-half", choices=("on", "off"), default=None, help="CUDA with AMP: score with a copy of the weights in the autocast dtype (default off; extend: as in the run)")
    ap.add_argument("--amp-dtype", choices=("auto", "fp16", "bf16"), default=None, help="autocast dtype; auto: bf16 on CUDA if supported (default auto; extend: as in the run)")
    args = ap.parse_args()
    if args.stage == "extend" and not args.out_id:
        ap.error("extend needs --out-id")
    {"negatives": stage_negatives, "run": stage_run, "pick": stage_pick, "extend": stage_extend}[args.stage](args)


if __name__ == "__main__":
    main()
