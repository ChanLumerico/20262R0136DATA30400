"""Sparse lexical retrievers (TF-IDF cosine and BM25) over the product catalog.

Scores are computed as a sparse product Q @ W^T, where W holds per-document term weights and Q
holds query term weights. With field_mode="sum", W is a weighted sum of per-field BM25 matrices,
which equals a weighted sum of per-field BM25 scores because scoring is linear in W.

Query modes (each query has 5 reviews):
  concat           reviews are concatenated; query term weight = raw term count
  binary           reviews are concatenated; query term weight = 1 for every distinct term
  per_review_norm  each review is scored separately, divided by its max score, then summed
  per_review_rrf   each review is scored separately; reciprocal-rank fusion of the 5 rankings
Note: with raw query counts, "sum of per-review scores" is identical to "concat" (linearity),
so it is not a separate mode.

Examples:
  python -m src.lexical --split val --model bm25 --fields title,store,features --k1 1.2 --b 0.75
  python -m src.lexical --split val --limit 200
  python -m src.lexical --split test --mask-train --exp-id A_test_bm25_mask
"""
import argparse
import dataclasses
import functools
import operator
import time

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

from src.common import CACHE_DIR, ROOT, SMOKE_DIR, SUBMISSION_DIR, load_all, load_split, save_result, set_seed, write_submission, TOP_K
from src.metrics import gold_ranks, summarize
from src.text import FIELDS, tokenize

N_REVIEWS = 5
QUERY_MODES = ("concat", "binary", "per_review_norm", "per_review_rrf")
DEPTH = 1000  # candidates kept per query (for Recall@1000 and later fusion)


@dataclasses.dataclass(frozen=True)
class LexConfig:
    model: str = "bm25"                # bm25 | tfidf
    fields: tuple = FIELDS
    field_mode: str = "concat"         # concat | sum (bm25 only)
    field_weights: tuple = None        # per-field weights for field_mode="sum"; None = all 1.0
    k1: float = 1.2
    b: float = 0.75
    query_mode: str = "concat"
    rrf_k: int = 60
    rrf_depth: int = 1000
    expansion: str = "none"            # none | concat | sum: add train reviews of the same item to its document
    expansion_weight: float = 1.0      # weight of the review-document BM25 score for expansion="sum"

    def as_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["fields"] = list(self.fields)
        d["field_weights"] = list(self.field_weights) if self.field_weights else None
        if self.model == "tfidf":
            for key in ("k1", "b"):
                d.pop(key)
        if self.query_mode != "per_review_rrf":
            for key in ("rrf_k", "rrf_depth"):
                d.pop(key)
        if self.expansion != "sum":
            d.pop("expansion_weight")
        return d


def _identity(tokens):
    return tokens


class Corpus:
    """Tokenized catalog: one term-count matrix per field over a shared vocabulary."""

    def __init__(self, catalog: list, extra_vocab_docs: list = None):
        """extra_vocab_docs: optional token lists (e.g. train reviews) whose terms are added to the vocabulary.
        Terms absent from the catalog get zero catalog weight, so catalog-only rankings are unchanged."""
        self.item_ids = [c["item_id"] for c in catalog]
        self.index = {item: k for k, item in enumerate(self.item_ids)}
        toks = {f: [tokenize(c.get(f, "")) for c in catalog] for f in FIELDS}
        self.vectorizer = CountVectorizer(analyzer=_identity, dtype=np.float32)
        self.vectorizer.fit([[t for f in FIELDS for t in toks[f][k]] for k in range(len(catalog))] + list(extra_vocab_docs or []))
        self.counts = {f: self.vectorizer.transform(toks[f]).tocsr() for f in FIELDS}
        self.n_docs = len(self.item_ids)
        self.n_vocab = len(self.vectorizer.vocabulary_)

    def transform_tokens(self, token_lists: list) -> sp.csr_matrix:
        return self.vectorizer.transform(token_lists).tocsr()

    def review_counts(self, queries: list) -> sp.csr_matrix:
        """(n*5 x V) count matrix; row 5*i+j is review j of query i. Out-of-vocabulary terms are dropped."""
        assert all(len(q["reviews"]) == N_REVIEWS for q in queries)
        return self.transform_tokens([tokenize(r["text"]) for q in queries for r in q["reviews"]])


def _bm25_idf(C: sp.csr_matrix) -> np.ndarray:
    n = C.shape[0]
    df = np.bincount(C.indices, minlength=C.shape[1]).astype(np.float64)
    return np.log1p((n - df + 0.5) / (df + 0.5))


def _bm25_doc_weights(C: sp.csr_matrix, k1: float, b: float) -> sp.csr_matrix:
    C = C.tocsr()
    C.sum_duplicates()
    dl = np.asarray(C.sum(1), dtype=np.float64).ravel()
    avgdl = max(dl.mean(), 1e-9)
    rows = np.repeat(np.arange(C.shape[0]), np.diff(C.indptr))
    tf = C.data.astype(np.float64)
    W = C.copy()
    W.data = (_bm25_idf(C)[C.indices] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl[rows] / avgdl))).astype(np.float32)
    return W


def topk(S: np.ndarray, k: int):
    """Top-k columns per row, sorted by score desc, ties broken by lower catalog index (deterministic)."""
    k = min(k, S.shape[1])
    part = np.argpartition(-S, k - 1, axis=1)[:, :k]
    sc = np.take_along_axis(S, part, 1)
    order = np.lexsort((part, -sc), axis=1)
    return np.take_along_axis(part, order, 1).astype(np.int32), np.take_along_axis(sc, order, 1).astype(np.float32)


class LexicalRetriever:
    def __init__(self, corpus: Corpus, cfg: LexConfig, review_docs: sp.csr_matrix = None):
        """review_docs: (n_docs x V) term counts of train reviews per item, required when cfg.expansion != 'none'."""
        if cfg.query_mode not in QUERY_MODES:
            raise ValueError(f"unknown query_mode {cfg.query_mode}")
        if cfg.expansion not in ("none", "concat", "sum"):
            raise ValueError(f"unknown expansion {cfg.expansion}")
        if cfg.expansion != "none" and (cfg.model != "bm25" or review_docs is None):
            raise ValueError("expansion requires model='bm25' and review_docs")
        self.corpus, self.cfg = corpus, cfg
        mats = [corpus.counts[f] for f in cfg.fields]
        if cfg.model == "tfidf":
            if cfg.field_mode != "concat":
                raise ValueError("tfidf supports field_mode='concat' only")
            C = functools.reduce(operator.add, mats)
            self.tfidf = TfidfTransformer().fit(C)
            W = self.tfidf.transform(C)
        elif cfg.model == "bm25":
            if cfg.expansion == "concat":
                if cfg.field_mode != "concat":
                    raise ValueError("expansion='concat' requires field_mode='concat'")
                mats = mats + [review_docs]
            if cfg.field_mode == "concat":
                W = _bm25_doc_weights(functools.reduce(operator.add, mats), cfg.k1, cfg.b)
            elif cfg.field_mode == "sum":
                weights = cfg.field_weights or (1.0,) * len(mats)
                assert len(weights) == len(mats), "field_weights must match fields"
                W = functools.reduce(operator.add, [w * _bm25_doc_weights(C, cfg.k1, cfg.b) for w, C in zip(weights, mats)])
            else:
                raise ValueError(f"unknown field_mode {cfg.field_mode}")
        else:
            raise ValueError(f"unknown model {cfg.model}")
        if cfg.expansion == "sum":
            W = W + cfg.expansion_weight * _bm25_doc_weights(review_docs, cfg.k1, cfg.b)
        self.WT = sp.csr_matrix(W.T, dtype=np.float32)

    def _weigh_queries(self, Q: sp.csr_matrix) -> sp.csr_matrix:
        if self.cfg.query_mode == "binary":
            Q = Q.copy()
            Q.data[:] = 1.0
        if self.cfg.model == "tfidf":
            Q = self.tfidf.transform(Q)
        return Q

    def score_block(self, R: sp.csr_matrix, n_rev: int = N_REVIEWS) -> np.ndarray:
        """Dense (b x n_docs) scores for a block of b queries given their (b*n_rev x V) review counts."""
        b = R.shape[0] // n_rev
        mode = self.cfg.query_mode
        if mode in ("concat", "binary"):
            agg = sp.kron(sp.eye(b, format="csr"), np.ones((1, n_rev)), format="csr").astype(np.float32)
            return (self._weigh_queries((agg @ R).tocsr()) @ self.WT).toarray()
        S = (self._weigh_queries(R) @ self.WT).toarray().reshape(b, n_rev, -1)
        if mode == "per_review_norm":
            return (S / np.maximum(S.max(2, keepdims=True), 1e-9)).sum(1)
        # per_review_rrf: only documents with a positive score contribute
        out = np.zeros((b, S.shape[2]), np.float32)
        depth = min(self.cfg.rrf_depth, S.shape[2])
        contrib = 1.0 / (self.cfg.rrf_k + np.arange(1, depth + 1, dtype=np.float32))
        rows = np.arange(b)[:, None]
        for j in range(n_rev):
            idx, sc = topk(S[:, j], depth)
            out[rows, idx] += np.where(sc > 0, contrib[None, :], 0.0)
        return out

    def search(self, R: sp.csr_matrix, k: int = DEPTH, masks: dict = None, batch: int = 256, n_rev: int = N_REVIEWS) -> dict:
        """Return {mask_name: (indices, scores)}; a mask is a boolean array over the catalog (True = excluded)."""
        masks = masks or {"all": None}
        if self.cfg.query_mode.startswith("per_review"):
            batch = max(1, batch // 4)
        n = R.shape[0] // n_rev
        out = {name: (np.empty((n, k), np.int32), np.empty((n, k), np.float32)) for name in masks}
        for s in range(0, n, batch):
            e = min(n, s + batch)
            S = self.score_block(R[s * n_rev:e * n_rev], n_rev)
            for name, m in masks.items():
                idx, sc = topk(S if m is None else np.where(m[None, :], -np.inf, S), k)
                out[name][0][s:e], out[name][1][s:e] = idx, sc
        return out


class Workspace:
    """Data shared across runs: tokenized catalog, validation/test review counts, train-item masks."""

    def __init__(self, limit: int = None, train_reviews: bool = False):
        """train_reviews=True also tokenizes all train reviews: their terms join the vocabulary and
        R_train (20k*5 x V, train file order) is kept for review-based document expansion."""
        t = time.time()
        catalog, train, test, _ = load_all()
        self.limit = limit
        val_ids = load_split()
        if train_reviews:
            train_tok = [tokenize(r["text"]) for q in train for r in q["reviews"]]
            self.corpus = Corpus(catalog, extra_vocab_docs=train_tok)
            self.R_train = self.corpus.transform_tokens(train_tok)
            del train_tok
            self.train_item_idx = np.array([self.corpus.index[q["item_id"]] for q in train])
            self.train_is_val = np.array([q["query_id"] in val_ids for q in train])
        else:
            self.corpus = Corpus(catalog)
        val = [q for q in train if q["query_id"] in val_ids][:limit]
        self.val_qids = [q["query_id"] for q in val]
        self.val_gold = np.array([self.corpus.index[q["item_id"]] for q in val])
        self.R_val = self.corpus.review_counts(val)
        test = test[:limit] if limit else test
        self.test_qids = [q["query_id"] for q in test]
        self.R_test = self.corpus.review_counts(test)
        # val: exclude the 18k train-split items; test: exclude all 20k train items
        self.mask_val = self._mask(q["item_id"] for q in train if q["query_id"] not in val_ids)
        self.mask_test = self._mask(q["item_id"] for q in train)
        print(f"[workspace] vocab={self.corpus.n_vocab:,} val={len(self.val_qids):,} test={len(self.test_qids):,} "
              f"masked(val/test)={int(self.mask_val.sum()):,}/{int(self.mask_test.sum()):,} ({time.time() - t:.1f}s)")

    def _mask(self, item_ids) -> np.ndarray:
        m = np.zeros(self.corpus.n_docs, bool)
        m[[self.corpus.index[i] for i in item_ids]] = True
        return m

    @property
    def smoke(self) -> bool:
        return self.limit is not None


def save_candidates(ws: Workspace, name: str, qids: list, idx: np.ndarray, sc: np.ndarray) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE_DIR / f"cands_{name}.npz", query_ids=np.array(qids), item_idx=idx, scores=sc)


def run_val(ws: Workspace, cfg: LexConfig, exp_id: str, mask_train: bool = False, save_cands: bool = False) -> dict:
    t = time.time()
    res = LexicalRetriever(ws.corpus, cfg).search(ws.R_val, masks={"m": ws.mask_val if mask_train else None})
    idx, sc = res["m"]
    ranks = gold_ranks(idx, ws.val_gold)
    metrics = summarize(ranks)
    runtime = round(time.time() - t, 1)
    save_result(exp_id, {**cfg.as_dict(), "split": "val", "mask_train": mask_train}, metrics, smoke=ws.smoke,
                runtime_sec=runtime, gold_rank=dict(zip(ws.val_qids, ranks.tolist())))
    if save_cands and not ws.smoke:
        save_candidates(ws, exp_id, ws.val_qids, idx, sc)
    print(f"[{exp_id}] R@10={metrics['recall@10']:.4f} R@100={metrics['recall@100']:.4f} "
          f"R@1000={metrics['recall@1000']:.4f} ({runtime}s)")
    return metrics


def run_test(ws: Workspace, cfg: LexConfig, exp_ids: dict, save_cands: bool = False, val_exps: dict = None) -> None:
    """exp_ids maps "nomask"/"mask" to the experiment id of each submission; one scoring pass serves both.
    val_exps optionally maps the same keys to the validation run that matches each submission."""
    t = time.time()
    masks = {name: (ws.mask_test if name == "mask" else None) for name in exp_ids}
    res = LexicalRetriever(ws.corpus, cfg).search(ws.R_test, masks=masks)
    runtime = round(time.time() - t, 1)
    ids = ws.corpus.item_ids
    for name, exp_id in exp_ids.items():
        idx, sc = res[name]
        preds = {q: [ids[j] for j in row[:TOP_K]] for q, row in zip(ws.test_qids, idx)}
        path = (SMOKE_DIR / "submissions" if ws.smoke else SUBMISSION_DIR) / f"{exp_id}.csv"
        write_submission(preds, [{"query_id": q} for q in ws.test_qids], set(ids), path)
        if save_cands and not ws.smoke:
            save_candidates(ws, exp_id, ws.test_qids, idx, sc)
        save_result(exp_id, {**cfg.as_dict(), "split": "test", "mask_train": name == "mask"}, {"kaggle_recall@10": None},
                    smoke=ws.smoke, runtime_sec=runtime, submission=str(path.relative_to(ROOT)),
                    val_exp=(val_exps or {}).get(name))
        print(f"[{exp_id}] test predictions done ({runtime}s){' [smoke: partial CSV]' if ws.smoke else ''}")


def config_from_args(args) -> LexConfig:
    return LexConfig(
        model=args.model, fields=tuple(args.fields.split(",")), field_mode=args.field_mode,
        field_weights=tuple(float(w) for w in args.field_weights.split(",")) if args.field_weights else None,
        k1=args.k1, b=args.b, query_mode=args.query_mode,
    )


def main():
    set_seed(42)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--model", choices=("bm25", "tfidf"), default="bm25")
    ap.add_argument("--fields", default=",".join(FIELDS))
    ap.add_argument("--field-mode", choices=("concat", "sum"), default="concat")
    ap.add_argument("--field-weights", default=None, help="comma-separated, aligned with --fields")
    ap.add_argument("--k1", type=float, default=1.2)
    ap.add_argument("--b", type=float, default=0.75)
    ap.add_argument("--query-mode", choices=QUERY_MODES, default="concat")
    ap.add_argument("--mask-train", action="store_true", help="exclude train items from the candidates")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N queries (smoke test)")
    ap.add_argument("--save-cands", action="store_true", help=f"save top-{DEPTH} candidates to cache/")
    ap.add_argument("--exp-id", default=None)
    args = ap.parse_args()

    cfg = config_from_args(args)
    exp_id = args.exp_id or f"lex_{args.split}_{cfg.model}_{'mask' if args.mask_train else 'nomask'}"
    ws = Workspace(limit=args.limit)
    if args.split == "val":
        run_val(ws, cfg, exp_id, mask_train=args.mask_train, save_cands=args.save_cands)
    else:
        run_test(ws, cfg, {"mask" if args.mask_train else "nomask": exp_id}, save_cands=args.save_cands)


if __name__ == "__main__":
    main()
