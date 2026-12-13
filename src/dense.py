"""Dense bi-encoder retrieval: zero-shot evaluation and fine-tuning with in-batch negatives.

The encoder is given by name (any Hugging Face encoder id or local checkpoint path), so changing models
needs no code change. `--model tiny-random` builds a small randomly initialized BERT with a WordPiece
vocabulary trained on catalog titles; it downloads nothing and is meant for smoke tests.

Query = the 5 reviews of a product; document = title | store | features | description of a catalog item.
  query-mode concat        reviews joined into one sequence (truncated at --query-max-len)
  query-mode mean_reviews  each review encoded separately (--review-max-len), embeddings averaged
Fine-tuning losses over in-batch negatives (each train item appears once, so no in-batch false negatives):
  listwise   softmax cross-entropy over the batch documents (InfoNCE)
  pairwise   mean softplus(s_neg - s_pos) over all in-batch negatives (RankNet-style)
  pointwise  binary cross-entropy, positive pair = 1, in-batch negatives = 0 (positives re-weighted)

Examples:
  python -m src.dense --model tiny-random --mode train --limit 200 --epochs 2      # smoke test, no download
  python -m src.dense --model bert-base-uncased --mode zeroshot --save-test --exp-id B1_zs_bert
  python -m src.dense --model <ms-marco-bi-encoder> --mode train --epochs 3 --save-test --exp-id B3_ft
Outputs: results/<exp_id>.json, results/cands/<exp_id>_{val,test}.npz (top-100 ids/scores and per-query
score mean/std for later fusion), submissions/<exp_id>.csv, checkpoints/<exp_id>/epoch_<n>/ (resumable).
--prune-optim keeps only the latest optimizer state while training and drops it once results are written (src.ckpt);
a finished, pruned run still loads (training is skipped), but it cannot be extended to more epochs.
"""
import argparse
import contextlib
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.ckpt import CKPT_DIR, strip_optimizer
from src.common import ROOT, RESULTS_DIR, SMOKE_DIR, SUBMISSION_DIR, TOP_K, load_all, load_split, save_result, set_seed, write_submission
from src.metrics import gold_ranks, summarize
from src.text import FIELDS, clean

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
TINY = "tiny-random"
SAVE_DEPTH = 100   # candidates saved per query for fusion
EVAL_DEPTH = 1000  # candidates used for Recall@1000


# ----------------------------------------------------------------------------- device / precision
def get_device(name: str = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_dtype(device: torch.device):
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float16 if device.type == "mps" else torch.bfloat16


def autocast(device: torch.device, enabled: bool, dtype=None):
    return torch.autocast(device.type, dtype=dtype or amp_dtype(device)) if enabled else contextlib.nullcontext()


def make_scaler(device: torch.device, enabled: bool, dtype=None):
    use = enabled and device.type == "cuda" and (dtype or amp_dtype(device)) == torch.float16
    try:
        return torch.amp.GradScaler("cuda", enabled=use)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=use)


# ----------------------------------------------------------------------------- text
def doc_text(c: dict) -> str:
    return " | ".join(clean(c.get(f) or "").strip() for f in FIELDS if (c.get(f) or "").strip())


def review_texts(q: dict) -> list:
    return [clean(r["text"]).strip() for r in q["reviews"]]


# ----------------------------------------------------------------------------- encoder
def build_tiny(texts: list):
    """Small random BERT + WordPiece tokenizer trained on the given texts (no download)."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    tok.train_from_iterator(texts, trainers.WordPieceTrainer(vocab_size=8000, special_tokens=specials))
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                                   sep_token="[SEP]", mask_token="[MASK]")
    cfg = BertConfig(vocab_size=len(fast), hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=128, max_position_embeddings=512)
    return fast, BertModel(cfg)


def st_pooling(name: str):
    """Pooling mode from a sentence-transformers 1_Pooling/config.json, if the model has one."""
    try:
        local = Path(name) / "1_Pooling" / "config.json"
        if local.exists():
            cfg = json.loads(local.read_text())
        else:
            from huggingface_hub import hf_hub_download
            cfg = json.loads(Path(hf_hub_download(name, "1_Pooling/config.json")).read_text())
    except Exception:
        return None
    if cfg.get("pooling_mode_cls_token"):
        return "cls"
    if cfg.get("pooling_mode_mean_tokens"):
        return "mean"
    return None


class Encoder(torch.nn.Module):
    def __init__(self, name: str, pooling: str, tiny_texts: list = None):
        """pooling must already be resolved ("mean" or "cls")."""
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        if name == TINY:
            self.tok, self.model = build_tiny(tiny_texts)
        else:
            self.tok = AutoTokenizer.from_pretrained(name)
            self.model = AutoModel.from_pretrained(name)
        self.pooling = pooling
        self.dim = self.model.config.hidden_size

    def forward(self, batch: dict) -> torch.Tensor:
        h = self.model(**batch).last_hidden_state
        if self.pooling == "cls":
            return h[:, 0]
        m = batch["attention_mask"].unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp(min=1.0)

    def tokenize(self, texts: list, max_len: int, device):
        return {k: v.to(device) for k, v in
                self.tok(texts, max_length=max_len, truncation=True, padding=True, return_tensors="pt").items()}


def resolve_sim(name: str, sim: str) -> str:
    if sim != "auto":
        return sim
    return "dot" if "dot" in name.lower() else "cos"


# ----------------------------------------------------------------------------- encoding and search
class Runner:
    def __init__(self, args, catalog: list):
        self.args = args
        self.device = get_device(args.device)
        self.amp = args.amp == "on" or (args.amp == "auto" and self.device.type == "cuda")
        self.sim = resolve_sim(args.model, args.sim)
        self.scale = args.scale if args.scale is not None else (20.0 if self.sim == "cos" else 1.0)
        tiny_texts = [c["title"] for c in catalog] if args.model == TINY else None
        pooling = args.pooling
        if pooling == "auto":  # resolved from the original model id, also when resuming from a checkpoint
            pooling = (st_pooling(args.model) if args.model != TINY else None) or "mean"
        self.enc = Encoder(args.model_path or args.model, pooling, tiny_texts).to(self.device)

    def _post(self, e: torch.Tensor) -> torch.Tensor:
        e = e.float()
        return F.normalize(e, dim=-1) if self.sim == "cos" else e

    def embed(self, texts: list, max_len: int, prefix: str, grad: bool = False) -> torch.Tensor:
        batch = self.enc.tokenize([prefix + t for t in texts], max_len, self.device)
        with autocast(self.device, self.amp), (contextlib.nullcontext() if grad else torch.no_grad()):
            return self._post(self.enc(batch))

    def embed_queries(self, queries: list, grad: bool = False) -> torch.Tensor:
        a = self.args
        if a.query_mode == "concat":
            return self.embed([" | ".join(review_texts(q)) for q in queries], a.query_max_len, a.query_prefix, grad)
        flat = [t for q in queries for t in review_texts(q)]
        e = self.embed(flat, a.review_max_len, a.query_prefix, grad).view(len(queries), -1, self.enc.dim).mean(1)
        return F.normalize(e, dim=-1) if self.sim == "cos" else e

    @torch.no_grad()
    def encode_docs(self, docs: list) -> torch.Tensor:
        self.enc.eval()
        order = np.argsort([-len(t) for t in docs], kind="stable")
        out = torch.empty((len(docs), self.enc.dim), dtype=torch.float32)
        bs = self.args.encode_batch_size
        for s in range(0, len(docs), bs):
            idx = order[s:s + bs]
            out[torch.as_tensor(idx)] = self.embed([docs[i] for i in idx], self.args.doc_max_len, self.args.doc_prefix).cpu()
        return out

    @torch.no_grad()
    def encode_queries(self, queries: list) -> torch.Tensor:
        self.enc.eval()
        lens = [sum(len(r["text"]) for r in q["reviews"]) for q in queries]
        order = np.argsort([-l for l in lens], kind="stable")
        out = torch.empty((len(queries), self.enc.dim), dtype=torch.float32)
        bs = max(1, self.args.encode_batch_size // (2 if self.args.query_mode == "concat" else 5))
        for s in range(0, len(queries), bs):
            idx = order[s:s + bs]
            out[torch.as_tensor(idx)] = self.embed_queries([queries[i] for i in idx]).cpu()
        return out

    @torch.no_grad()
    def search(self, Q: torch.Tensor, D: torch.Tensor, k: int):
        """Top-k (indices, scores) plus per-query mean/std of scores over the whole catalog."""
        Dd = D.to(self.device)
        n = Q.shape[0]
        idx = np.empty((n, k), np.int32)
        sc = np.empty((n, k), np.float32)
        mu = np.empty(n, np.float32)
        sd = np.empty(n, np.float32)
        for s in range(0, n, 512):
            S = Q[s:s + 512].to(self.device) @ Dd.T
            v, i = S.topk(k, dim=1)
            idx[s:s + 512], sc[s:s + 512] = i.cpu().numpy(), v.float().cpu().numpy()
            mu[s:s + 512], sd[s:s + 512] = S.mean(1).cpu().numpy(), S.std(1).cpu().numpy()
        return idx, sc, mu, sd


# ----------------------------------------------------------------------------- training
def loss_fn(S: torch.Tensor, kind: str) -> torch.Tensor:
    """S: (B x B) scaled scores; diagonal = positives."""
    B = S.shape[0]
    target = torch.arange(B, device=S.device)
    if kind == "listwise":
        return F.cross_entropy(S, target)
    pos = S.diagonal()
    off = ~torch.eye(B, dtype=torch.bool, device=S.device)
    if kind == "pairwise":
        return F.softplus(S - pos[:, None])[off].mean()
    if kind == "pointwise":
        labels = torch.eye(B, device=S.device)
        return F.binary_cross_entropy_with_logits(S, labels, pos_weight=torch.tensor(float(max(B - 1, 1)), device=S.device))
    raise ValueError(kind)


def latest_checkpoint(exp_id: str):
    d = CKPT_DIR / exp_id
    eps = sorted((int(p.name.split("_")[1]), p) for p in d.glob("epoch_*") if (p / "state.pt").exists()) if d.exists() else []
    return eps[-1] if eps else (0, None)


# ----------------------------------------------------------------------------- main
def evaluate(runner, D, queries, gold):
    Q = runner.encode_queries(queries)
    idx, sc, mu, sd = runner.search(Q, D, EVAL_DEPTH)
    return summarize(gold_ranks(idx, gold)), (idx, sc, mu, sd)


def save_cands(path: Path, qids, res):
    idx, sc, mu, sd = res
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, query_ids=np.array(qids), item_idx=idx[:, :SAVE_DEPTH], scores=sc[:, :SAVE_DEPTH].astype(np.float16),
                        score_mean=mu, score_std=sd)


def main():
    set_seed(42)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help=f"HF model id, local path, or '{TINY}'")
    ap.add_argument("--mode", choices=("zeroshot", "train"), default="zeroshot")
    ap.add_argument("--exp-id", default=None)
    ap.add_argument("--pooling", choices=("auto", "mean", "cls"), default="auto")
    ap.add_argument("--sim", choices=("auto", "cos", "dot"), default="auto", help="auto: dot if 'dot' in the model name")
    ap.add_argument("--scale", type=float, default=None, help="score scale in the loss (default 20 for cos, 1 for dot)")
    ap.add_argument("--query-mode", choices=("concat", "mean_reviews"), default="concat")
    ap.add_argument("--query-max-len", type=int, default=512)
    ap.add_argument("--review-max-len", type=int, default=128)
    ap.add_argument("--doc-max-len", type=int, default=256)
    ap.add_argument("--query-prefix", default="")
    ap.add_argument("--doc-prefix", default="")
    ap.add_argument("--loss", choices=("listwise", "pairwise", "pointwise"), default="listwise")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--encode-batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--grad-ckpt", choices=("auto", "on", "off"), default="auto", help="auto: on for CUDA training")
    ap.add_argument("--train-all", action="store_true", help="train on all 20k train queries (no validation)")
    ap.add_argument("--save-test", action="store_true", help="write the test submission and test candidates")
    ap.add_argument("--prune-optim", action="store_true", help="keep only the latest optimizer state; drop it once results are written")
    ap.add_argument("--limit", type=int, default=None, help="first N train/val/test queries (smoke test)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--amp", choices=("auto", "on", "off"), default="auto", help="auto: on for CUDA")
    ap.add_argument("--model-path", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    exp_id = args.exp_id or f"dense_{args.mode}_{Path(args.model).name}"
    smoke = args.limit is not None
    t0 = time.time()

    catalog, train, test, _ = load_all()
    val_ids = load_split()
    val = [q for q in train if q["query_id"] in val_ids][:args.limit]
    tr = (train if args.train_all else [q for q in train if q["query_id"] not in val_ids])[:args.limit]
    test = test[:args.limit] if smoke else test
    index = {c["item_id"]: k for k, c in enumerate(catalog)}
    docs = [doc_text(c) for c in catalog]
    val_gold = np.array([index[q["item_id"]] for q in val])

    start_epoch, ckpt = (latest_checkpoint(exp_id) if args.mode == "train" else (0, None))
    if ckpt is not None and args.model != TINY:
        args.model_path = str(ckpt)
    runner = Runner(args, catalog)
    if ckpt is not None and args.model == TINY:  # tiny tokenizer/model are rebuilt deterministically, then weights loaded
        runner.enc.model.load_state_dict(torch.load(ckpt / "tiny_model.pt", map_location="cpu"))
    dev = runner.device
    print(f"[{exp_id}] device={dev} amp={runner.amp} sim={runner.sim} pooling={runner.enc.pooling} dim={runner.enc.dim} "
          f"train={len(tr):,} val={len(val):,} test={len(test):,} resume_from_epoch={start_epoch}")

    config = {k: v for k, v in vars(args).items() if k != "model_path"}
    config.update(sim_resolved=runner.sim, pooling_resolved=runner.enc.pooling, scale_resolved=runner.scale, amp_resolved=runner.amp)
    env = {"device": str(dev), "torch": torch.__version__, "python": platform.python_version(),
           "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None}
    history = []

    if args.mode == "train":
        if args.grad_ckpt == "on" or (args.grad_ckpt == "auto" and dev.type == "cuda"):
            runner.enc.model.gradient_checkpointing_enable()
        opt = torch.optim.AdamW(runner.enc.parameters(), lr=args.lr, weight_decay=0.01)
        steps_per_epoch = math.ceil(len(tr) / args.batch_size)
        total = steps_per_epoch * args.epochs
        warm = int(args.warmup * total)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, warm)) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
        scaler = make_scaler(dev, runner.amp)
        if ckpt is not None:
            state = torch.load(ckpt / "state.pt", map_location="cpu")
            history = state["history"]
            if start_epoch < args.epochs:  # a finished run may have had its optimizer state pruned (src.ckpt)
                if "optimizer" not in state:
                    raise RuntimeError(f"{ckpt / 'state.pt'} has no optimizer state (pruned); cannot resume training")
                opt.load_state_dict(state["optimizer"])
                sched.load_state_dict(state["scheduler"])
        gold_docs = [docs[index[q["item_id"]]] for q in tr]
        for epoch in range(start_epoch + 1, args.epochs + 1):
            runner.enc.train()
            perm = np.random.default_rng(42 + epoch).permutation(len(tr))
            te, run_loss = time.time(), 0.0
            for step, s in enumerate(range(0, len(tr), args.batch_size)):
                b = perm[s:s + args.batch_size]
                if len(b) < 2:
                    continue
                q = runner.embed_queries([tr[i] for i in b], grad=True)
                d = runner.embed([gold_docs[i] for i in b], args.doc_max_len, args.doc_prefix, grad=True)
                loss = loss_fn(runner.scale * (q @ d.T), args.loss)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(runner.enc.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                run_loss += loss.item()
                if step % 50 == 0:
                    print(f"  epoch {epoch} step {step}/{steps_per_epoch} loss {loss.item():.4f} ({time.time() - te:.0f}s)")
            rec = {"epoch": epoch, "train_loss": round(run_loss / max(1, steps_per_epoch), 4), "train_sec": round(time.time() - te, 1)}
            if val and not args.train_all:
                D = runner.encode_docs(docs)
                rec["val"], _ = evaluate(runner, D, val, val_gold)
                print(f"  epoch {epoch} val R@10={rec['val']['recall@10']:.4f} R@100={rec['val']['recall@100']:.4f}")
            history.append(rec)
            out = CKPT_DIR / exp_id / f"epoch_{epoch}"
            out.mkdir(parents=True, exist_ok=True)
            if args.model == TINY:
                torch.save(runner.enc.model.state_dict(), out / "tiny_model.pt")
            else:
                runner.enc.model.save_pretrained(out)
                runner.enc.tok.save_pretrained(out)
            torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "history": history, "epoch": epoch}, out / "state.pt")
            if args.prune_optim:  # only the latest optimizer state is needed to resume
                strip_optimizer(exp_id, keep_latest=True)

    # final evaluation (and test predictions) with the current weights
    te = time.time()
    D = runner.encode_docs(docs)
    metrics, res_val = evaluate(runner, D, val, val_gold) if val and not args.train_all else ({}, None)
    out_dir = SMOKE_DIR if smoke else RESULTS_DIR
    extra = {}
    if res_val is not None:
        save_cands(out_dir / "cands" / f"{exp_id}_val.npz", [q["query_id"] for q in val], res_val)
        extra["gold_rank"] = dict(zip([q["query_id"] for q in val], gold_ranks(res_val[0], val_gold).tolist()))
    if args.save_test:
        res_test = runner.search(runner.encode_queries(test), D, SAVE_DEPTH)
        save_cands(out_dir / "cands" / f"{exp_id}_test.npz", [q["query_id"] for q in test], res_test)
        ids = [c["item_id"] for c in catalog]
        preds = {q["query_id"]: [ids[j] for j in row[:TOP_K]] for q, row in zip(test, res_test[0])}
        path = (SMOKE_DIR / "submissions" if smoke else SUBMISSION_DIR) / f"{exp_id}.csv"
        write_submission(preds, test, set(ids), path)
        extra["submission"] = str(path.relative_to(ROOT))
        metrics["kaggle_public_recall@10"] = None
    save_result(exp_id, config, metrics, smoke=smoke, env=env, history=history, eval_sec=round(time.time() - te, 1),
                runtime_sec=round(time.time() - t0, 1), val_exp=exp_id if res_val is not None else None, **extra)
    if metrics.get("recall@10") is not None:
        print(f"[{exp_id}] val R@10={metrics['recall@10']:.4f} R@100={metrics['recall@100']:.4f} R@1000={metrics['recall@1000']:.4f}")
    if args.mode == "train" and args.prune_optim:  # results are written, so the run no longer needs to resume
        strip_optimizer(exp_id)
    print(f"[{exp_id}] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
