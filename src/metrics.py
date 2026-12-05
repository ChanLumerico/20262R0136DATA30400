"""Retrieval metrics computed from ranked candidate indices."""
import numpy as np


def gold_ranks(ranked: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """0-based rank of the gold index in each row of `ranked` (n x K); -1 if it is not in the top K."""
    hit = ranked == gold[:, None]
    return np.where(hit.any(1), hit.argmax(1), -1)


def summarize(ranks: np.ndarray, ks=(10, 100, 1000)) -> dict:
    found = ranks >= 0
    out = {f"recall@{k}": round(float(np.mean(found & (ranks < k))), 4) for k in ks}
    top10 = found & (ranks < 10)
    rr = np.zeros(len(ranks))
    rr[top10] = 1.0 / (ranks[top10] + 1)
    out["mrr@10"] = round(float(rr.mean()), 4)
    out["n"] = int(len(ranks))
    return out
