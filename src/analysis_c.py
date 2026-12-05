"""Relate Kaggle scores of the C1/C2 submissions to their validation scenarios (aggregate numbers only).

Linear model: Kaggle - V1 = a + q * (V2* - V1). If V2* measured the review-route benefit exactly, q would be the share
of test queries whose gold is a train item (0 <= q <= 1).
  prereg_fit   fitted on the first three scored submissions only; its predictions for the later probes were written
               down before those probes were scored, so the errors here are honest out-of-sample errors.
  linear_all   the same model refitted on every scored submission.
  free_all     Kaggle = a + b1 * V1 + b2 * V2* (no constraint), as a check for a different linear mix.
Writes results/C_kaggle_fit.json.
Usage: python -m src.analysis_c [--tag B3] [--prereg id,id,id]
"""
import argparse
import json

import numpy as np

from src.common import RESULTS_DIR, set_seed

PREREG = "C1_test_B3_alpha0.2,C2_test_B3_a0.2_w0.1_t5,C2_test_B3_a0.2_w0.2_t5"


def lstsq(A: np.ndarray, y: np.ndarray):
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef, y - A @ coef


def main():
    set_seed(42)
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="B3")
    ap.add_argument("--prereg", default=PREREG, help="exp ids of the submissions the first fit used")
    args = ap.parse_args()
    c2 = json.loads((RESULTS_DIR / f"C_{args.tag}_summary.json").read_text())["c2"]
    pts = []
    for p in sorted(RESULTS_DIR.glob(f"C[12]_test_{args.tag}_*.json")):
        d = json.loads(p.read_text())
        k = d["metrics"].get("kaggle_public_recall@10")
        name = d["exp_id"].replace("_test", "")
        if k is None or name not in c2:
            continue
        v1, v2 = c2[name]["V1"]["recall@10"], c2[name]["V2s"]["recall@10"]
        pts.append({"exp_id": d["exp_id"], "kaggle": k, "V1": v1, "V2s": v2, "V2s_minus_V1": round(v2 - v1, 4)})
    pts.sort(key=lambda p: p["V2s_minus_V1"])
    ids = [p["exp_id"] for p in pts]
    V1, V2, K = (np.array([p[k] for p in pts]) for k in ("V1", "V2s", "kaggle"))
    x, y = V2 - V1, K - V1
    A = np.stack([np.ones_like(x), x], 1)
    r = lambda v: round(float(v), 4)

    pre = np.array([i in args.prereg.split(",") for i in ids])
    (a0, q0), _ = lstsq(A[pre], y[pre])
    pred0 = V1 + a0 + q0 * x
    prereg = {"points": [i for i, m in zip(ids, pre) if m], "a": r(a0), "q": r(q0),
              "predictions": {i: {"predicted": r(pred0[j]), "kaggle": r(K[j]), "error": r(K[j] - pred0[j])}
                              for j, i in enumerate(ids) if not pre[j]}}
    (a1, q1), res1 = lstsq(A, y)
    (c0, b1, b2), res2 = lstsq(np.stack([np.ones_like(x), V1, V2], 1), K)
    best = ids[int(np.argmax(K))]
    out = {"points": pts, "n_points": len(pts), "best_kaggle": best, "prereg_fit": prereg,
           "linear_all": {"a": r(a1), "q": r(q1), "residuals": dict(zip(ids, map(r, res1))), "max_abs_residual": r(np.abs(res1).max())},
           "free_all": {"a": r(c0), "b_V1": r(b1), "b_V2s": r(b2), "residuals": dict(zip(ids, map(r, res2))),
                        "max_abs_residual": r(np.abs(res2).max())}}
    (RESULTS_DIR / "C_kaggle_fit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "points"}, indent=1))


if __name__ == "__main__":
    main()
