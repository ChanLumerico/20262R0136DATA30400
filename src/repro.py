"""Checks used by scripts/run.sh while it reproduces the final submission (aggregates and ids only).

The reproduction writes under RESULTS_DIR / SUBMISSION_DIR (redirected to outputs/repro/<mode> by run.sh); the
references below are the tracked files of the original runs (results/, submissions/), read directly.
  python -m src.repro data           the 4 data files match results/data_md5.txt
  python -m src.repro split          the regenerated validation split equals the tracked one
  python -m src.repro fusion         the fusion chose the same alpha as the original run (C1_B3_alpha0.2)
  python -m src.repro cands          the regenerated T1 test lists equal the lists the cross-encoders' logits belong to
  python -m src.repro compare F.csv  the reproduced submission against the submitted one
"""
import argparse
import hashlib
import json
import sys

import numpy as np

from src.common import DATA_DIR, RESULTS_DIR, ROOT, data_md5, set_seed

REF_RESULTS = ROOT / "results"
FINAL = "M5_test_C2_ce_ltr_csls_sinkhorn"       # submitted file (#31), Kaggle public Recall@10 in results/<FINAL>.json
C1_VAL = "C1_B3_alpha0.2"
T1_TEST = "T1_test_C2_B3_a0.2_w0.3_t4_csls_sinkhorn"
CES = ("M4k100_ce", "M5k100_ce")


def fail(msg: str):
    print(f"[repro] FAILED: {msg}")
    sys.exit(1)


def check_data():
    expected = {line.split()[1].split("/")[-1]: line.split()[0]
                for line in (REF_RESULTS / "data_md5.txt").read_text().splitlines() if line.strip()}
    actual = data_md5()
    bad = [f for f, m in expected.items() if actual.get(f) != m]
    if bad:
        fail(f"data files differ from results/data_md5.txt: {bad} (DATA_DIR={DATA_DIR})")
    print(f"[repro] data: the 4 files match results/data_md5.txt ({DATA_DIR})")


def check_split():
    new = json.loads((RESULTS_DIR / "split_val.json").read_text())["val_query_ids"]
    ref = json.loads((REF_RESULTS / "split_val.json").read_text())["val_query_ids"]
    if sorted(new) != sorted(ref):
        fail(f"validation split differs from results/split_val.json ({len(set(new) & set(ref))} of {len(ref)} ids shared)")
    print(f"[repro] split: same {len(ref):,} validation queries as results/split_val.json")


def check_fusion():
    s = json.loads((RESULTS_DIR / "C_B3_summary.json").read_text())
    if s["best_c1"] != C1_VAL:
        fail(f"fusion chose {s['best_c1']} instead of {C1_VAL}; the later stages are fixed to alpha = 0.2")
    print(f"[repro] fusion: {s['best_c1']} chosen on val (R@10 {s['table'][s['best_c1']]['recall@10']})")


def check_cands():
    t1 = np.load(RESULTS_DIR / "cands" / f"{T1_TEST}.npz")
    pos = {q: i for i, q in enumerate(t1["query_ids"].tolist())}
    for name in CES:
        ce = np.load(RESULTS_DIR / "cands" / f"{name}_test.npz")
        K = ce["item_idx"].shape[1]
        same = t1["item_idx"][[pos[q] for q in ce["query_ids"].tolist()], :K] == ce["item_idx"]
        if not same.all():
            fail(f"T1 test lists differ from the lists of the {name} logits in {(~same.all(1)).sum():,} queries")
        print(f"[repro] cands: T1 top-{K} lists of all {len(pos):,} test queries equal the lists of the {name} logits")


def compare(path: str):
    ref = ROOT / "submissions" / f"{FINAL}.csv"
    a, b = open(path, "rb").read(), ref.read_bytes()
    kaggle = json.loads((REF_RESULTS / f"{FINAL}.json").read_text())["metrics"].get("kaggle_public_recall@10")
    if hashlib.md5(a).digest() == hashlib.md5(b).digest():
        print(f"[repro] {path}: identical to submissions/{FINAL}.csv (Kaggle public Recall@10 {kaggle})")
        return

    def top(raw):
        return {r.split(",")[0]: r.split(",")[1:] for r in raw.decode().splitlines()[1:]}
    A, B = top(a), top(b)
    if set(A) != set(B):
        fail(f"{path} and the submitted file cover different queries")
    top1 = np.mean([A[q][0] == B[q][0] for q in B])
    top10 = np.mean([len(set(A[q]) & set(B[q])) for q in B]) / 10
    print(f"[repro] {path}: differs from submissions/{FINAL}.csv; top-1 same for {top1:.4f} of the queries, "
          f"top-10 overlap {top10:.4f} (expected after retraining on a GPU: training is not bit-reproducible)")


def main():
    set_seed(42)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=("data", "split", "fusion", "cands", "compare"))
    ap.add_argument("path", nargs="?")
    args = ap.parse_args()
    if args.check == "compare":
        compare(args.path)
    else:
        {"data": check_data, "split": check_split, "fusion": check_fusion, "cands": check_cands}[args.check]()


if __name__ == "__main__":
    main()
