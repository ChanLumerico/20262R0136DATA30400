"""Build report figures from results/*.json (aggregate metrics only; no review text is read).

Usage: python -m src.report_figures
Writes report/figures/*.png
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.common import RESULTS_DIR, ROOT, set_seed  # noqa: E402

FIG_DIR = ROOT / "report" / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # validated categorical slots 1-3
GRAY, TEXT, TEXT2, GRID = "#b8b8b8", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load(exp_id):
    return json.loads((RESULTS_DIR / f"{exp_id}.json").read_text())


def fig_a_runs():
    """All validation runs of experiment A, grouped by stage; selected configs highlighted."""
    summary = json.loads((RESULTS_DIR / "A_summary.json").read_text())
    selected = {r["selected"] for r in summary["runs"] if "selected" in r}
    selected |= {"A1_tfidf_all", "A5_query_binary"}
    runs = [r for r in summary["runs"] if "exp_id" in r and r["exp_id"] != "A6_best_nomask"]
    labels = [r["exp_id"] for r in runs][::-1]
    r10 = [r["metrics"]["recall@10"] for r in runs][::-1]
    colors = [ORANGE if l == "A6_best_mask" else BLUE if l in selected else GRAY for l in labels]
    fig, ax = plt.subplots(figsize=(6.4, 7.2))
    y = np.arange(len(labels))
    ax.barh(y, r10, color=colors, height=0.7)
    for yi, v in zip(y, r10):
        ax.text(v + 0.005, yi, f"{v:.3f}", va="center", fontsize=7, color=TEXT)
    ax.set_yticks(y, labels, fontsize=7)
    ax.text(0.005, y[0] - 0.75, "orange: train items masked; rejected on Kaggle (0.275), not a valid proxy",
            fontsize=7, color=TEXT2, va="top")
    ax.set_xlabel("Validation Recall@10 (2,000 queries)")
    ax.set_xlim(0, 0.65)
    ax.grid(axis="y", visible=False)
    ax.set_title("Experiment A: every validation run (blue = kept as best of its stage)", fontsize=9, loc="left", color=TEXT)
    fig.savefig(FIG_DIR / "a_runs.png")
    plt.close(fig)


def fig_a4_grid():
    """k1 x b heatmap of validation Recall@10, including the one-step extension."""
    k1s, bs = (0.6, 1.2, 2.0, 3.0), (0.3, 0.6, 0.9, 1.0)
    grid = np.full((len(k1s), len(bs)), np.nan)
    for i, k1 in enumerate(k1s):
        for j, b in enumerate(bs):
            for prefix in ("A4", "A4ext"):
                p = RESULTS_DIR / f"{prefix}_k1_{k1}_b_{b}.json"
                if p.exists():
                    grid[i, j] = json.loads(p.read_text())["metrics"]["recall@10"]
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    im = ax.imshow(grid, cmap="Blues", origin="lower", vmin=np.nanmin(grid) - 0.03, vmax=np.nanmax(grid))
    for i in range(len(k1s)):
        for j in range(len(bs)):
            v = grid[i, j]
            dark = v > np.nanmin(grid) + 0.6 * (np.nanmax(grid) - np.nanmin(grid))
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8, color="white" if dark else TEXT)
    ax.add_patch(plt.Rectangle((-0.5, -0.5), 3, 3, fill=False, ec=TEXT2, lw=1.2, ls="--"))
    ax.set_xticks(range(len(bs)), [str(b) for b in bs])
    ax.set_yticks(range(len(k1s)), [str(k) for k in k1s])
    ax.set_xlabel("b (length normalization)")
    ax.set_ylabel("k1 (term-frequency saturation)")
    ax.grid(False)
    ax.set_title("BM25 k1 x b, val Recall@10\n(dashed box = original 3x3 grid; outer row/column = extension)", fontsize=8, loc="left", color=TEXT)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(FIG_DIR / "a4_grid.png")
    plt.close(fig)


def fig_recall_curve():
    """Recall@k for k = 1..1000 from per-query gold ranks."""
    series = [("A1_tfidf_all", "TF-IDF (A1)", AQUA), ("A2_bm25_all", "BM25 default (A2)", ORANGE),
              ("A6_best_nomask", "BM25 best (A5/A6)", BLUE)]
    ks = np.unique(np.logspace(0, 3, 60).astype(int))
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for exp_id, label, color in series:
        ranks = np.array(list(load(exp_id)["gold_rank"].values()))
        rec = [np.mean((ranks >= 0) & (ranks < k)) for k in ks]
        ax.plot(ks, rec, color=color, lw=2, label=f"{label}: R@10 {load(exp_id)['metrics']['recall@10']:.3f}")
    ax.axvline(10, color=TEXT2, lw=0.8, ls=":")
    ax.text(10.5, 0.05, "k = 10 (metric)", fontsize=7, color=TEXT2)
    ax.set_xscale("log")
    ax.set_xlabel("k (candidates kept)")
    ax.set_ylabel("Validation Recall@k")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Lexical retrieval: recall as the candidate list grows", fontsize=9, loc="left", color=TEXT)
    fig.savefig(FIG_DIR / "recall_curve.png")
    plt.close(fig)


def fig_val_vs_kaggle():
    """Local validation vs Kaggle public score for every scored submission."""
    pts = []
    for p in sorted(RESULTS_DIR.glob("*.json")):
        d = json.loads(p.read_text())
        if not isinstance(d, dict) or not isinstance(d.get("metrics"), dict):
            continue
        kag = d["metrics"].get("kaggle_public_recall@10")
        if kag is None:
            continue
        if d.get("val_exp"):
            pts.append((d["exp_id"], load(d["val_exp"])["metrics"]["recall@10"], kag, "direct"))
        elif d.get("val_estimate"):
            est = next(v for k2, v in d["val_estimate"].items() if k2.startswith("mean_"))
            pts.append((d["exp_id"], est, kag, "estimate"))
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    lim = (0.2, 0.72)
    ax.plot(lim, lim, color=TEXT2, lw=0.8, ls="--")
    ax.text(0.24, 0.215, "val = Kaggle", fontsize=7, color=TEXT2, rotation=40)
    c2 = [p for p in pts if p[0].startswith("C2_")]  # a tight cluster: one group label, the best one named
    best_c2 = max(c2, key=lambda p: p[2]) if c2 else None
    for exp_id, v, k, kind in pts:
        masked = "mask" in exp_id and "nomask" not in exp_id
        color, marker = (AQUA, "^") if kind == "estimate" else (ORANGE, "s") if masked else (BLUE, "o")
        ax.scatter(v, k, s=60, color=color, marker=marker, edgecolor="white", lw=1.5, zorder=3)
        name = exp_id.replace("_test", "").replace("_B3_a0.2", "")
        if exp_id.startswith("C2_"):
            if best_c2 and exp_id == best_c2[0]:
                ax.annotate(f"best: {name} ({k:.3f})", (v, k), xytext=(-4, 7), textcoords="offset points", fontsize=6, color=TEXT, ha="right")
            continue
        ax.annotate(name, (v, k), xytext=(6, -3), textcoords="offset points", fontsize=6, color=TEXT)
    if c2:
        anchor = min(c2, key=lambda p: p[1])
        ax.annotate(f"C2: {len(c2)} review-route settings\n(see c_kaggle_fit.png)", (anchor[1], anchor[2]), xytext=(0.36, 0.655),
                    fontsize=6, color=TEXT2, arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.6))
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("Local validation Recall@10")
    ax.set_ylabel("Kaggle public Recall@10")
    ax.set_title("Validation vs Kaggle (circle = validation run, square = masked,\ntriangle = A7/C2, x is a mean of two val scenarios)", fontsize=8, loc="left", color=TEXT)
    fig.savefig(FIG_DIR / "val_vs_kaggle.png")
    plt.close(fig)


def fig_a7_tradeoff():
    """A7: V1 (gold not expanded) vs V2 (gold expanded) validation Recall@10."""
    table = json.loads((RESULTS_DIR / "A7_summary.json").read_text())["table"]
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    for m in np.arange(0.25, 0.5, 0.05):
        xs = np.linspace(0, 0.6, 50)
        ax.plot(xs, 2 * m - xs, color=GRID, lw=0.8, zorder=1)
        ax.text(min(2 * m - 0.36, 0.55), 0.36, f"mean {m:.2f}", fontsize=6, color=TEXT2, rotation=-45)
    fam = {"none": ("no expansion", TEXT, "D"), "naive": ("naive expansion (concat / sum)", ORANGE, "s"),
           "zfuse": ("calibrated z-fusion", BLUE, "o")}
    seen = set()
    for name, r in table.items():
        f = "none" if name == "none" else ("zfuse" if name.startswith("zfuse") else "naive")
        label, color, marker = fam[f]
        ax.scatter(r["V1"]["recall@10"], r["V2"]["recall@10"], s=40, color=color, marker=marker, edgecolor="white", lw=1.2,
                   zorder=3, label=None if f in seen else label)
        seen.add(f)
        if name in ("none", "concat", "sum_w2", "zfuse_w1_t5", "zfuse_w0.5_t5", "zfuse_w1_t2"):
            ax.annotate(name, (r["V1"]["recall@10"], r["V2"]["recall@10"]), xytext=(5, 3), textcoords="offset points", fontsize=7, color=TEXT)
    ax.set_xlim(-0.02, 0.55)
    ax.set_ylim(0.35, 0.58)
    ax.set_xlabel("V1 Recall@10 (gold item has no train reviews)")
    ax.set_ylabel("V2 Recall@10 (gold item has train reviews)")
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title("A7: review expansion helps when the gold has reviews,\nhurts when it does not", fontsize=8, loc="left", color=TEXT)
    fig.savefig(FIG_DIR / "a7_tradeoff.png")
    plt.close(fig)


def fig_b_training():
    """B3 fine-tuning: validation recall per epoch, with zero-shot dense and best BM25 as references."""
    p = RESULTS_DIR / "B3_ft_msmarco_listwise.json"
    if not p.exists():
        return
    hist = json.loads(p.read_text())["history"]
    ep = [0] + [h["epoch"] for h in hist]
    zs = load("B2_zs_msmarco_bert_dot")["metrics"]
    bm = load("A6_best_nomask")["metrics"]
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    for key, color, label in (("recall@10", BLUE, "Recall@10"), ("recall@100", ORANGE, "Recall@100")):
        ys = [zs[key]] + [h["val"][key] for h in hist]
        ax.plot(ep, ys, color=color, lw=2, marker="o", ms=5, label=label)
        ax.annotate(f"{ys[-1]:.3f}", (ep[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", fontsize=7, color=TEXT, va="center")
        ax.axhline(bm[key], color=color, lw=0.8, ls="--")
        ax.text(0.05, bm[key] + 0.018, f"BM25 best {key.split('@')[0][0].upper()}@{key.split('@')[1]} {bm[key]:.3f}", fontsize=7, color=TEXT2)
    ax.set_xticks(ep, ["0\n(zero-shot)"] + [str(e) for e in ep[1:]])
    ax.set_xlabel("Fine-tuning epoch")
    ax.set_ylabel("Validation recall")
    ax.set_ylim(0.3, 1.0)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("B3: bi-encoder fine-tuning (MS MARCO init, list-wise in-batch negatives)", fontsize=8, loc="left", color=TEXT)
    fig.savefig(FIG_DIR / "b3_training.png")
    plt.close(fig)


def fig_c_fusion():
    """C: (left) BM25 weight alpha in z_d + alpha*z_b; (right) review-route cost (V1) vs benefit (V2*)."""
    p = RESULTS_DIR / "C_B3_summary.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    t, c2 = d["table"], d["c2"]
    alphas = sorted(float(k.split("alpha")[1]) for k in t if "alpha" in k)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.6))
    for key, color, label in (("recall@10", BLUE, "Recall@10"), ("recall@100", ORANGE, "Recall@100")):
        ys = [t[f"C1_B3_alpha{a:g}"][key] for a in alphas]
        ax1.plot(alphas, ys, color=color, lw=2, marker="o", ms=4, label=label)
        ax1.axhline(t["C1_B3_rrf"][key], color=color, lw=0.8, ls=":")
    ax1.text(0.62, t["C1_B3_rrf"]["recall@10"] + 0.006, "RRF (dotted)", fontsize=7, color=TEXT2)
    best = d["alpha"]
    ax1.annotate(f"alpha={best:g}: {t[d['best_c1']]['recall@10']:.3f}", (best, t[d["best_c1"]]["recall@10"]),
                 xytext=(8, 8), textcoords="offset points", fontsize=7, color=TEXT)
    ax1.set_xlabel("alpha (BM25 weight; dense weight = 1)")
    ax1.set_ylabel("Validation recall")
    ax1.legend(loc="center right", fontsize=7)
    ax1.set_title("C1: dense (B3) + alpha * BM25", fontsize=8, loc="left", color=TEXT)
    ref = c2[d["best_c1"]]
    markers = {3.0: "^", 4.0: "s", 5.0: "o"}
    ws = sorted({float(k.split("_w")[1].split("_")[0]) for k in c2 if k.startswith("C2")})
    cmap = plt.get_cmap("Blues")
    for k, r in c2.items():
        if not k.startswith("C2"):
            continue
        w = float(k.split("_w")[1].split("_")[0]); tau = float(k.split("_t")[-1])
        ax2.scatter(r["V1"]["recall@10"], r["V2s"]["recall@10"], s=36, marker=markers[tau], edgecolor="white", lw=1,
                    color=cmap(0.35 + 0.65 * ws.index(w) / max(1, len(ws) - 1)), zorder=3)
    ax2.scatter(ref["V1"]["recall@10"], ref["V2s"]["recall@10"], s=50, marker="D", color=TEXT, zorder=4)
    ax2.annotate("w = 0 (C1)", (ref["V1"]["recall@10"], ref["V2s"]["recall@10"]), xytext=(-52, -12), textcoords="offset points", fontsize=7, color=TEXT)
    for k in d["c2_ranking"][:2]:
        r = c2[k]
        ax2.annotate(k.split("_a")[1].split("_", 1)[1], (r["V1"]["recall@10"], r["V2s"]["recall@10"]), xytext=(5, 4),
                     textcoords="offset points", fontsize=7, color=TEXT)
    for tau, m in markers.items():
        ax2.scatter([], [], marker=m, color=cmap(0.7), label=f"tau = {tau:g}")
    ax2.legend(loc="lower left", fontsize=7, title="darker = larger w (0.1 to 1)", title_fontsize=7)
    ax2.set_xlabel("V1 Recall@10 (gold has no train reviews)")
    ax2.set_ylabel("V2* Recall@10 (gold has train reviews)")
    ax2.set_title("C2: adding the review route w * max(0, z_r - tau)", fontsize=8, loc="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "c_fusion.png")
    plt.close(fig)


def fig_c_kaggle_fit():
    """Kaggle score of each C1/C2 submission against the strength of the review route (V2* - V1), with the
    predictions the first three points made for the later probes (recorded before those were scored)."""
    p = RESULTS_DIR / "C_kaggle_fit.json"
    if not p.exists():
        return
    fit = json.loads(p.read_text())
    pts = fit["points"]  # sorted by V2* - V1
    pre = fit["prereg_fit"]
    label = lambda e: "C1 (no review route)" if e.startswith("C1") else e.split("_B3_a0.2_")[1].replace("_t", ", τ=").replace("w", "w=")
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    xs = [pt["V2s_minus_V1"] for pt in pts]
    ks = [pt["kaggle"] for pt in pts]
    ax.plot(xs, ks, color=BLUE, lw=1.2, zorder=2)
    ax.scatter(xs, ks, s=50, color=BLUE, edgecolor="white", lw=1.2, zorder=3, label="Kaggle public (observed)")
    first = True
    for pt in pts:
        pr = pre["predictions"].get(pt["exp_id"])
        if pr is None:
            continue
        x = pt["V2s_minus_V1"]
        ax.plot([x, x], [pr["predicted"], pt["kaggle"]], color=ORANGE, lw=0.8, ls=":", zorder=1)
        ax.scatter(x, pr["predicted"], s=50, facecolor="white", edgecolor=ORANGE, lw=1.5, zorder=3,
                   label=f"prediction from the first 3 points (q = {pre['q']:.2f}), made before scoring" if first else None)
        first = False
    best = max(pts, key=lambda pt: pt["kaggle"])
    for pt in pts:
        off = (10, 4) if pt is best else (-4, -13)  # the best point's hollow prediction sits right above it
        ax.annotate(f"{label(pt['exp_id'])}: {pt['kaggle']:.3f}", (pt["V2s_minus_V1"], pt["kaggle"]), xytext=off,
                    textcoords="offset points", fontsize=7, color=TEXT, ha="right" if pt["V2s_minus_V1"] > 0.15 else "left",
                    fontweight="bold" if pt is best else "normal")
    ax.set_xlim(-0.01, 0.2)
    ax.set_ylim(0.64, 0.73)
    ax.set_xlabel("V2* - V1 on validation (gain minus cost of the review route)")
    ax.set_ylabel("Kaggle public Recall@10")
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    ax.set_title("The review route's Kaggle gain saturates: the linear extrapolation overshoots", fontsize=8, loc="left", color=TEXT)
    fig.savefig(FIG_DIR / "c_kaggle_fit.png")
    plt.close(fig)


def fig_c3():
    """C3: V1 (cost) vs V2* (gain) Recall@10 of the lexical review route (C2 grid), lexical + dense review route,
    and the dense review route replacing the lexical one."""
    p = RESULTS_DIR / "C3_B3_summary.json"
    if not p.exists():
        return
    s = json.loads(p.read_text())
    c2 = json.loads((RESULTS_DIR / "C_B3_summary.json").read_text())["c2"]
    t = s["table"]
    pt = lambda r: (r["V1"]["recall@10"], r["V2s"]["recall@10"])
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for m in np.arange(0.56, 0.66, 0.02):  # iso-mean lines
        xs = np.linspace(0.45, 0.66, 20)
        ax.plot(xs, 2 * m - xs, color=GRID, lw=0.7, zorder=1)
    x, y = zip(*[pt(r) for k, r in c2.items() if k.startswith("C2_")])
    ax.scatter(x, y, s=22, color=GRAY, zorder=2, label="lexical review route only (C2 grid)")
    on = [k for k in t if "_r0.3t4_d" in k]
    x, y = zip(*[pt(t[k]) for k in on])
    ax.scatter(x, y, s=30, color=BLUE, edgecolor="white", lw=0.8, zorder=3, label="lexical (w=0.3, τ=4) + dense review route")
    rep = sorted((k for k in t if "_r0t0_d" in k), key=lambda k: float(k.split("_d")[1].split("t")[0]))
    x, y = zip(*[pt(t[k]) for k in rep])
    ax.plot(x, y, color=AQUA, lw=1.2, zorder=3)
    ax.scatter(x, y, s=36, color=AQUA, edgecolor="white", lw=0.8, zorder=4, label="dense review route instead of lexical (τ=4)")
    kag = {}  # validation name -> Kaggle score of its B3 test submission
    for p2 in list(RESULTS_DIR.glob("C2_test_B3_*.json")) + list(RESULTS_DIR.glob("C3_test_B3_*.json")):
        d = json.loads(p2.read_text())
        if d["metrics"].get("kaggle_public_recall@10") is not None:
            kag[d["exp_id"].replace("_test", "")] = d["metrics"]["kaggle_public_recall@10"]
    for k in rep:
        w = k.split("_d")[1].split("t")[0]
        txt = f"w={w}" + (f"  Kaggle {kag[k]:.3f}" if k in kag else "")
        ax.annotate(txt, pt(t[k]), xytext=(5, 3), textcoords="offset points", fontsize=6.5, color=TEXT if k in kag else TEXT2,
                    fontweight="bold" if k in kag else "normal")
    for k, r in c2.items():
        if k in kag and k != "C2_B3_a0.2_w0.3_t4":
            ax.annotate(f"Kaggle {kag[k]:.3f}", pt(r), xytext=(5, -9), textcoords="offset points", fontsize=6.5, color=TEXT2)
    bx, by = pt(t[s["base"]])
    ax.scatter(bx, by, s=70, marker="D", color=TEXT, edgecolor="white", lw=1, zorder=5, label="base = C2 best on Kaggle (w=0.3, τ=4)")
    ax.annotate(f"Kaggle {kag.get('C2_B3_a0.2_w0.3_t4', float('nan')):.3f}", (bx, by), xytext=(6, -11), textcoords="offset points",
                fontsize=6.5, color=TEXT, fontweight="bold")
    ax.set_xlim(0.47, 0.66)
    ax.set_ylim(0.635, 0.695)
    ax.set_xlabel("V1 Recall@10 (gold has no train reviews: cost)")
    ax.set_ylabel("V2* Recall@10 (gold has train reviews: gain)")
    ax.legend(loc="lower left", fontsize=6.5, frameon=False)
    ax.set_title("C3: same validation position, lower Kaggle. The dense review route sits on the\nlexical frontier in validation but scores 0.01-0.015 lower on Kaggle (gray lines: equal mean)", fontsize=8, loc="left", color=TEXT)
    fig.savefig(FIG_DIR / "c3_fusion.png")
    plt.close(fig)


def fig_t1():
    """T1 transductive re-ranking: gain vs pool size (BM25 testbed) and share of errors fixed vs collision rate."""
    if not (RESULTS_DIR / "T1_testbed.json").exists():
        return
    m = load("T1_testbed")["metrics"]
    bm, val = m["bm25_train"]["curve"], m["val_C1"]["curve"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.5))
    n = np.array([int(k) for k in bm])
    for key, color, label in (("csls_sinkhorn", BLUE, "CSLS then capacity Sinkhorn"), ("csls", AQUA, "CSLS"), ("sinkhorn", ORANGE, "capacity Sinkhorn")):
        g = np.array([bm[k][f"{key}_gain@10"] for k in bm]) * 100
        a1.plot(n, g, color=color, lw=2, marker="o", ms=5, mec="white", mew=1.2, label=label)
        a1.annotate(f"{g[-1]:+.1f}", (n[-1], g[-1]), xytext=(5, -3), textcoords="offset points", fontsize=7, color=TEXT)
    a1.axvline(19858, color=TEXT2, lw=0.8, ls=":")
    a1.text(18300, 0.1, "test size (19,858)", fontsize=7, color=TEXT2, ha="right", va="bottom", rotation=90)
    a1.set_xscale("log")
    a1.set_xlabel("Queries in the pool (golds distinct)")
    a1.set_ylabel("Recall@10 gain over BM25 (points)")
    a1.legend(fontsize=7, loc="upper left")
    a1.set_title("BM25 on train queries: the gain grows with the pool", fontsize=8, loc="left", color=TEXT)
    for curve, color, label in ((bm, BLUE, "BM25, train queries"), (val, ORANGE, "fused C1, val queries")):
        x = [curve[k]["base_shared_top1"] for k in curve]
        y = [100 * curve[k]["csls_sinkhorn_gain@10"] / (1 - curve[k]["base_recall@10"]) for k in curve]
        a2.plot(x, y, color=color, lw=2, marker="o", ms=5, mec="white", mew=1.2, label=label)
    t1 = sorted(RESULTS_DIR.glob("T1_test_*_csls_sinkhorn.json"))
    if t1:
        d = json.loads(t1[0].read_text())
        xs = d["diagnostics"]["shared_top1_before"]
        a2.axvline(xs, color=TEXT2, lw=0.8, ls=":")
        a2.text(xs, 1.0, f" test: {xs:.0%} share\n their top-1", fontsize=7, color=TEXT2, ha="right", va="bottom")
        kag, base = d["metrics"].get("kaggle_public_recall@10"), load(d["config"]["base_submission"]).get("metrics", {}).get("kaggle_public_recall@10") \
            if (RESULTS_DIR / f"{d['config']['base_submission']}.json").exists() else None
        if kag is not None and base:
            yk = 100 * (kag - base) / (1 - base)
            a2.scatter(xs, yk, s=70, color=TEXT, marker="D", edgecolor="white", lw=1.5, zorder=4)
            a2.annotate(f"test on Kaggle: {base:.3f} -> {kag:.3f}", (xs, yk), xytext=(0.28, 12.0), textcoords="data",
                        fontsize=7, color=TEXT, ha="left", va="center", arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.6))
    a2.set_xlabel("Queries whose top-1 item is shared (base ranking)")
    a2.set_ylabel("Share of misses fixed (% of 1 - R@10)")
    a2.legend(fontsize=7, loc="upper left")
    a2.set_title("CSLS then Sinkhorn: errors fixed vs collision rate", fontsize=8, loc="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "t1_transductive.png")
    plt.close(fig)


def fig_m3():
    """M2/M3 on val: the cross-encoder alone and the LTR stack, overall and by the first-stage rank of the gold."""
    name = "M3_test_C2_ce_ltr_csls_sinkhorn"
    if not (RESULTS_DIR / f"{name}.json").exists():
        return
    v = load(name)["metrics"]["val"]
    methods = (("first_stage", GRAY, "first stage (C1 fusion)"), ("cross_encoder", ORANGE, "cross-encoder alone (M2)"),
               ("ltr_2fold", BLUE, "LTR: first stage + cross-encoder (M3)"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.4), gridspec_kw={"width_ratios": [1, 1.6]})
    w = 0.26
    for j, (key, color, label) in enumerate(methods):
        ys = [100 * v[key][f"recall@{k}"] for k in (1, 10)]
        xs = np.arange(2) + (j - 1) * (w + 0.02)
        a1.bar(xs, ys, width=w, color=color, label=label, edgecolor="white", linewidth=1)
        for x, y in zip(xs, ys):
            a1.text(x, y + 0.8, f"{y:.1f}", ha="center", va="bottom", fontsize=7, color=TEXT)
    a1.set_xticks(range(2), ["Recall@1", "Recall@10"])
    a1.set_ylabel("Val (2,000 queries, top-50 list), %")
    a1.set_ylim(0, 80)
    a1.grid(axis="x", visible=False)
    a1.set_title("Val recall", fontsize=8, loc="left", color=TEXT)
    b = v["top10_by_first_stage_rank"]
    keys = list(b)
    for j, (key, color, label) in enumerate(methods):
        ys = [100 * b[k][key] for k in keys]
        xs = np.arange(len(keys)) + (j - 1) * (w + 0.02)
        a2.bar(xs, ys, width=w, color=color, label=label, edgecolor="white", linewidth=1)
        for x, y in zip(xs, ys):
            a2.text(x, y + 0.8, f"{y:.0f}", ha="center", va="bottom", fontsize=7, color=TEXT)
    a2.set_xticks(range(len(keys)), [f"rank {k}\n(n={b[k]['n']})" if k.split("-")[0] != k.split("-")[1] else f"rank 1\n(n={b[k]['n']})" for k in keys])
    a2.set_xlabel("Rank of the gold under the first stage")
    a2.set_ylabel("Gold in the top-10 after re-ranking, %")
    a2.set_ylim(0, 118)
    a2.set_yticks(range(0, 101, 20))
    a2.grid(axis="x", visible=False)
    a2.legend(fontsize=7, loc="upper right")
    a2.set_title("Where the gains come from (LTR fitted out of fold)", fontsize=8, loc="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "m3_reranker.png")
    plt.close(fig)


def fig_m4():
    """M4 training process: train loss and val Recall@10 after every epoch (cross-encoder alone and the 2-fold LTR stack)."""
    if not (RESULTS_DIR / "M4_ce.json").exists():
        return
    d, m2 = load("M4_ce"), load("M2_ce")
    hist, sel = d["history"], d.get("selected_epoch")
    ep = [h["epoch"] for h in hist]
    base = d["metrics"]["val"]["base"]["recall@10"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.3))
    a1.plot(ep, [h["train_loss"] for h in hist], color=ORANGE, lw=2, marker="o", ms=5, label="M4: 3-epoch schedule")
    a1.plot([1], [m2["history"][0]["train_loss"]], ls="none", marker="o", ms=6, mfc="white", mec=ORANGE, mew=1.5, label="M2: 1-epoch schedule")
    a1.axhline(np.log(8), color=GRAY, lw=1, ls="--")
    a1.text(3.05, np.log(8) - 0.05, "random guess (ln 8)", fontsize=7, color=TEXT2, ha="right", va="top")
    for h in hist:
        a1.annotate(f"{h['train_loss']:.2f}", (h["epoch"], h["train_loss"]), xytext=(6, 4), textcoords="offset points", fontsize=7, color=TEXT)
    a1.set_xticks(ep)
    a1.set_xlim(0.7, 3.3)
    a1.set_ylim(0, 2.3)
    a1.set_xlabel("Epoch (18,000 train queries each)")
    a1.set_ylabel("Train loss (listwise, 1 gold + 7 negatives)")
    a1.legend(fontsize=7, loc="lower left")
    a1.set_title("Training loss", fontsize=8, loc="left", color=TEXT)
    for key, color, label, m2v in (("val_ce_recall@10", ORANGE, "cross-encoder alone", m2["metrics"]["val"]["ce"]["recall@10"]),
                                   ("val_stack_2fold_recall@10", BLUE, "LTR stack (2-fold)", load("M3_test_C2_ce_ltr")["metrics"]["val"]["ltr_2fold"]["recall@10"])):
        ys = [100 * h[key] for h in hist]
        a2.plot(ep, ys, color=color, lw=2, marker="o", ms=5, label=label)
        a2.plot([1], [100 * m2v], ls="none", marker="o", ms=6, mfc="white", mec=color, mew=1.5)
        for e, y in zip(ep, ys):
            a2.annotate(f"{y:.1f}", (e, y), xytext=(6, -10 if color == ORANGE else 4), textcoords="offset points", fontsize=7, color=TEXT)
    a2.axhline(100 * base, color=GRAY, lw=1, ls="--")
    a2.text(0.75, 100 * base + 0.3, f"first stage (C1) {100 * base:.2f}", fontsize=7, color=TEXT2, va="bottom")
    if sel:
        a2.axvline(sel, color=TEXT2, lw=0.8, ls=":")
        a2.text(sel - 0.05, 66.9, "selected\n(rule fixed\nbefore the run)", fontsize=6.5, color=TEXT2, ha="right", va="top")
    a2.plot([], [], ls="none", marker="o", ms=6, mfc="white", mec=TEXT2, mew=1.5, label="M2 (1-epoch schedule)")
    a2.set_xticks(ep)
    a2.set_xlim(0.7, 3.3)
    a2.set_ylim(60, 72)
    a2.set_xlabel("Epoch")
    a2.set_ylabel("Val Recall@10 (2,000 queries, top-50), %")
    a2.legend(fontsize=7, loc="lower right")
    a2.set_title("Validation after every epoch", fontsize=8, loc="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "m4_training.png")
    plt.close(fig)


def fig_framework():
    """Framework diagram of the final pipeline (no data; the structure of src/fusion.py, transductive.py, rerank.py, r2r.py, route_stack.py)."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(9.0, 6.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 84)
    ax.axis("off")
    fills = {"route": (BLUE, "#e9f2fc"), "rerank": (ORANGE, "#fdeee6"), "t1": (AQUA, "#e3f6f1"), "io": (TEXT2, "#f4f4f4")}

    def box(x, y, w, h, kind, title, lines=(), note=None):
        edge, fill = fills[kind]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec=edge, lw=1.2))
        n = len(lines) + (note is not None)
        top = y + h / 2 + 1.55 * n
        ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=8.2, fontweight="bold", color=TEXT)
        for k, s in enumerate(lines):
            ax.text(x + w / 2, top - 3.1 * (k + 1), s, ha="center", va="center", fontsize=6.8, color=TEXT)
        if note:
            ax.text(x + w / 2, top - 3.1 * (len(lines) + 1), note, ha="center", va="center", fontsize=6.4, color=TEXT2, style="italic")

    def arrow(p, q, style="-|>", ls="-", color=TEXT2):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle=style, color=color, lw=1.0, ls=ls, shrinkA=0, shrinkB=0))

    def path(points, ls="-", color=TEXT2):
        xs, ys = zip(*points)
        ax.plot(xs[:-1], ys[:-1], color=color, lw=1.0, ls=ls)
        arrow(points[-2], points[-1], ls=ls, color=color)

    o = 12  # stage 1 sits 12 units above stage 2
    ax.text(1, 70 + o, "Stage 1  candidate generation (every query on its own)", fontsize=8.5, color=TEXT, fontweight="bold", va="center")
    ax.text(1, 41.5, "Stage 2  re-ranking the top candidates", fontsize=8.5, color=TEXT, fontweight="bold", va="center")
    box(1, 46.5 + o, 11, 12, "io", "Query", ["5 reviews of", "one product"])
    routes = [(58.5, "Dense bi-encoder (B3)", ["msmarco-bert-base-dot-v5, fine-tuned"], "trained: 18k train queries, in-batch listwise"),
              (48, "BM25 on catalog text", ["k1 = 3, b = 1, binary query terms"], None),
              (37.5, "Train-review route", ["BM25 vs. the reviews of train items"], "weight chosen with Kaggle probes")]
    for y, title, lines, note in routes:
        box(16, y + o, 29, 9.5, "route", title, lines, note)
        arrow((12, 52.5 + o), (16, y + o + 4.75))
        arrow((45, y + o + 4.75), (50, 52.5 + o))
    box(50, 45.5 + o, 22, 14, "route", "z-score fusion", ["$z_d + 0.2\\,z_b + 0.3\\,\\max(0, z_r - 4)$", "top-200 per query"])
    arrow((72, 52.5 + o), (76, 52.5 + o))
    box(76, 45.5 + o, 23.5, 14, "t1", "T1 re-ranking", ["CSLS, then capacity Sinkhorn", "pool: all 19,858 test queries", "re-orders the top-100"])
    # candidate lists -> the two feature blocks; first-stage score s -> stack (dashed)
    path([(87.75, 45.5 + o), (87.75, 46), (16, 46), (16, 38)])
    ax.text(53, 45.3, "230 candidates per query (T1 top-100, fused ranks 101-200, 30 dense)", fontsize=6.6, color=TEXT2,
            ha="left", va="top")
    path([(51.5, 45.5 + o), (51.5, 38)], ls="--")
    ax.text(52.3, 40.5, "first-stage score s", fontsize=6.6, color=TEXT2, ha="left", va="center")
    box(1, 22, 30, 16, "rerank", "Two cross-encoders $c_k$",
        ["M4 (bert-base), M5 (bert-large)", "score the top-100 of the 230",
         "loss: 1 gold vs. 7 hard negatives"], "trained: 18k train queries")
    box(1, 4, 30, 16, "rerank", "Train-review features $r$",
        ["R2 cross-encoder: query reviews vs. the", "train reviews (centered per query)",
         "dense review route, time and rating gaps"], "R2 trained: 18k train items")
    arrow((31, 30), (34.5, 27))
    arrow((31, 12), (34.5, 15))
    box(34.5, 4, 34, 34, "rerank", "Regime-gated LTR stack",
        ["expert A: items with train reviews (fit on V2*)", "expert B: items without them (fit on V1)",
         "each: conditional logit on $s, c_k, r$", "",
         "gate $\\pi(q)$ = P(gold has train reviews | q)", "logistic regression, 5 query-level inputs", "",
         "$\\log \\pi + \\log P_A(d|q)$  or  $\\log(1-\\pi) + \\log P_B(d|q)$"],
        "fitted: 2k val queries x 2 scenarios")
    arrow((68.5, 21), (71.5, 21))
    box(71.5, 13, 15.5, 16, "t1", "T1 again", ["CSLS, then", "capacity Sinkhorn", "on $\\log P(d|q)$"], "no test labels")
    arrow((87, 21), (89.5, 21))
    box(89.5, 15, 10, 12, "io", "Output", ["top-10", "item ids"])
    ax.text(1, 1.2, "Blue: per-query retrieval and fusion.  Green: transductive step (one item is the gold of at most one query).  "
            "Orange: learned re-ranking.", fontsize=6.6, color=TEXT2, va="center")
    fig.savefig(FIG_DIR / "framework.png")
    plt.close(fig)


def fig_kaggle_progress():
    """Kaggle public Recall@10 of the best submission after each stage of the final pipeline."""
    steps = [("A_test_bm25_nomask", "BM25"), ("B3_ft_msmarco_listwise", "dense\nbi-encoder (B3)"), ("C1_test_B3_alpha0.2", "fusion\ndense + BM25"),
             ("C2_test_B3_a0.2_w0.3_t4", "+ train-review\nroute"), ("T1_test_C2_B3_a0.2_w0.3_t4_csls_sinkhorn", "+ T1"),
             ("M5_test_C2_ce_ltr", "+ cross-encoders\nLTR stack"), ("M5_test_C2_ce_ltr_csls_sinkhorn", "+ T1 again"),
             ("R1_test_route_ltr_csls_sinkhorn", "+ review route\n& review times"),
             ("R3_test_route_ltr_csls_sinkhorn", "+ R2 (review vs.\nreview CE)"),
             # the Qwen3-Reranker submissions (#38-#43) are left out: that model is not in the final pipeline (note 44)
             ("N2_test_route_ltr_csls_sinkhorn", "+ 230 candidates,\nregime gate")]
    pts = []
    for exp, label in steps:
        if (RESULTS_DIR / f"{exp}.json").exists():
            k = load(exp)["metrics"].get("kaggle_public_recall@10")
            if k is not None:
                pts.append((label, k))
    if len(pts) < 2:
        return
    fig, ax = plt.subplots(figsize=(13.4, 3.4))
    x = np.arange(len(pts))
    ys = np.array([k for _, k in pts]) * 100
    # baseline, first-stage retrieval, T1, then every later step is a re-ranking (stack) change
    colors = [GRAY] + [BLUE] * 3 + [AQUA] + [ORANGE] + [AQUA] + [ORANGE] * max(0, len(pts) - 7)
    ax.bar(x, ys, width=0.62, color=colors[:len(pts)], edgecolor="white", linewidth=1)
    for i, y in enumerate(ys):
        ax.text(i, y + 0.8, f"{y / 100:.3f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
        if i:
            ax.text(i, 3, f"+{(ys[i] - ys[i - 1]) / 100:.3f}", ha="center", va="bottom", fontsize=6.8, color="white", fontweight="bold")
    ax.set_xticks(x, [l for l, _ in pts], fontsize=7)
    ax.set_ylabel("Kaggle public Recall@10, %")
    ax.set_ylim(0, 90)
    ax.grid(axis="x", visible=False)
    ax.set_title("Best submission after each stage (white: gain over the previous stage)", fontsize=8, loc="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "kaggle_progress.png")
    plt.close(fig)


def main():
    set_seed(42)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for f in (fig_a_runs, fig_a4_grid, fig_recall_curve, fig_val_vs_kaggle, fig_a7_tradeoff, fig_b_training, fig_c_fusion, fig_c_kaggle_fit, fig_c3, fig_t1,
              fig_m3, fig_m4, fig_framework, fig_kaggle_progress):
        f()
        print(f"built {f.__name__}")


if __name__ == "__main__":
    main()
