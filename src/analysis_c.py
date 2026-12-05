"""Relate Kaggle scores of the C2 submissions to their validation scenarios (aggregate numbers only).

Model: Kaggle - V1 = a + q * (V2* - V1). If V2* measured the review-route benefit exactly, q would be the share of
test queries whose gold is a train item (0 <= q <= 1). q > 1 means V2* underestimates that benefit.
Writes results/C_kaggle_fit.json with the fit and the implied prediction for every validated C2 setting.
Usage: python -m src.analysis_c [--tag B3]
"""
import argparse
import json

import numpy as np

from src.common import RESULTS_DIR, set_seed


def main():
    set_seed(42)
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="B3")
    args = ap.parse_args()
    summ = json.loads((RESULTS_DIR / f"C_{args.tag}_summary.json").read_text())
    c2 = summ["c2"]
    pts = []
    for p in sorted(RESULTS_DIR.glob(f"C[12]_test_{args.tag}_*.json")):
        d = json.loads(p.read_text())
        k = d["metrics"].get("kaggle_public_recall@10")
        name = d["exp_id"].replace("_test", "")
        if k is None or name not in c2:
            continue
        v1, v2 = c2[name]["V1"]["recall@10"], c2[name]["V2s"]["recall@10"]
        pts.append({"exp_id": d["exp_id"], "kaggle": k, "V1": v1, "V2s": v2})
    x = np.array([p["V2s"] - p["V1"] for p in pts])
    y = np.array([p["kaggle"] - p["V1"] for p in pts])
    A = np.stack([np.ones_like(x), x], 1)
    (a, q), *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ np.array([a, q])
    pred = {n: round(float(r["V1"]["recall@10"] + a + q * (r["V2s"]["recall@10"] - r["V1"]["recall@10"])), 4) for n, r in c2.items()}
    out = {"points": pts, "a": round(float(a), 4), "q": round(float(q), 4), "max_abs_residual": round(float(np.abs(resid).max()), 4),
           "n_points": len(pts), "prediction_by_setting": dict(sorted(pred.items(), key=lambda kv: -kv[1]))}
    (RESULTS_DIR / "C_kaggle_fit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "prediction_by_setting"}, indent=1))
    print("top predictions:", list(out["prediction_by_setting"].items())[:8])


if __name__ == "__main__":
    main()
