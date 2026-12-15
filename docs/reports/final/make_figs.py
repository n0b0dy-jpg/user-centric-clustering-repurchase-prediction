"""Figures for the two-page final report, authored at final print size.

Widths are chosen so that the PNG is placed at 1:1 scale on A4:
  pipeline : 7.28 in  (full 186 mm text width)
  panels   : 3.44 in  (one column of the two-column layout)

All numbers come from the committed artefacts, so the figure cannot drift
away from outputs/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent

INK = "#1b2733"
MUTED = "#7b8794"
ACCENT = "#1f6fb4"
WARM = "#c46a35"
PALE = "#9db8d2"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 6.5,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": "#42505d",
    "ytick.color": "#42505d",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 400,
    "savefig.dpi": 400,
})


def pipeline(path: Path) -> None:
    rows = [
        [
            ("Raw data", "UCI Online Retail II\n805,549 lines\n5,878 customers", "A"),
            ("Cleaning + windows", "valid IDs, qty > 0\nobs 2010-12 → 2011-06", "A"),
            ("Features", "RFM + 20 behavioural\n23 predictors", "A"),
            ("Customer split", "70 / 15 / 15 stratified\n1,902 / 408 / 408", "A"),
        ],
        [
            ("Segmentation", "log1p + standardise\nK-Means, k = 2", "C"),
            ("Cluster features", "cluster ID +\ncentroid distances", "C"),
            ("Supervised models", "LR · RF · MLP\n6 sets × 3 treatments", "B + C"),
            ("Validation → test", "validation selects\ntest scored once", "B"),
        ],
    ]
    fig, ax = plt.subplots(figsize=(7.28, 2.02))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    w, gap, x0 = 21.4, 3.6, 1.6
    tops = (96, 44)
    h = 38
    for r, row in enumerate(rows):
        for c, (title, body, owner) in enumerate(row):
            x = x0 + c * (w + gap)
            y = tops[r] - h
            hot = owner in ("C", "B + C")
            ax.add_patch(FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.4",
                linewidth=0.9, edgecolor=ACCENT if hot else "#c3ced9",
                facecolor="#e9f1f9" if hot else "#f4f7fa"))
            ax.text(x + w / 2, y + h - 6.4, title, ha="center", va="center",
                    fontsize=6.8, fontweight="bold", color=INK)
            ax.text(x + w / 2, y + h / 2 - 2.2, body, ha="center", va="center",
                    fontsize=6.1, color="#3c4b59", linespacing=1.45)
            ax.text(x + w / 2, y + 5.4, owner, ha="center", va="center", fontsize=5.8,
                    color=ACCENT if hot else MUTED,
                    fontweight="bold" if hot else "normal")
            if c < 3:
                ax.add_patch(FancyArrowPatch(
                    (x + w + 0.3, y + h / 2), (x + w + gap - 0.3, y + h / 2),
                    arrowstyle="-|>", mutation_scale=7, linewidth=0.8, color=MUTED))

    # connector: end of row 1 -> start of row 2
    xe = x0 + 3 * (w + gap) + w / 2
    ax.plot([xe, xe], [tops[0] - h - 0.3, 51], color=MUTED, linewidth=0.8)
    ax.plot([xe, x0 + w / 2], [51, 51], color=MUTED, linewidth=0.8)
    ax.add_patch(FancyArrowPatch((x0 + w / 2, 50.6), (x0 + w / 2, tops[1] + 0.2),
                                 arrowstyle="-|>", mutation_scale=7, linewidth=0.8,
                                 color=MUTED))

    fig.subplots_adjust(left=0.004, right=0.996, top=0.995, bottom=0.005)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def ablation(path: Path) -> dict:
    table = pd.read_csv(REPO / "outputs" / "mlp" / "ablation_results.csv")
    order = ["01_rfm", "02_rfm_behavior", "03_rfm_cluster_id",
             "04_rfm_cluster_distances", "05_rfm_behavior_cluster_distances"]
    labels = {
        "01_rfm": "RFM",
        "02_rfm_behavior": "RFM +\nbehaviour",
        "03_rfm_cluster_id": "RFM +\ncluster ID",
        "04_rfm_cluster_distances": "RFM +\ndistance",
        "05_rfm_behavior_cluster_distances": "RFM + beh.\n+ distance",
    }
    table = table.set_index("experiment").loc[order]
    auc = table["test_roc_auc"].to_numpy()
    names = [labels[e] for e in table.index]
    colors = [WARM if e == "05_rfm_behavior_cluster_distances" else PALE for e in table.index]

    fig, ax = plt.subplots(figsize=(3.44, 1.66))
    bars = ax.bar(range(len(order)), auc - 0.5, bottom=0.5, color=colors, width=0.62)
    for bar, a in zip(bars, auc):
        ax.text(bar.get_x() + bar.get_width() / 2, a + 0.0035, f"{a:.3f}",
                ha="center", va="bottom", fontsize=6.4, color=INK)
    ax.set_xticks(range(len(order)), names, fontsize=5.8, linespacing=1.25)
    ax.set_ylim(0.48, 0.775)
    ax.set_yticks([0.5, 0.6, 0.7], ["0.50\nchance", "0.60", "0.70"])
    ax.tick_params(axis="x", length=0, pad=2)
    ax.tick_params(axis="y", labelsize=5.8)
    ax.set_ylabel("test ROC-AUC", fontsize=6.2)
    ax.grid(axis="y", alpha=0.18, linewidth=0.5)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.155, right=0.98, top=0.96, bottom=0.235)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return dict(zip(table.index, auc))


def clusters(path: Path) -> None:
    summary = json.loads((REPO / "outputs" / "clustering" / "run_summary.json").read_text())
    n = [summary["cluster_counts_train"]["0"], summary["cluster_counts_train"]["1"]]
    r = [summary["repurchase_rates_train_by_cluster"]["0"] * 100,
         summary["repurchase_rates_train_by_cluster"]["1"] * 100]

    fig, ax = plt.subplots(figsize=(3.44, 1.46))
    bars = ax.bar(["Segment 0", "Segment 1"], r, color=[PALE, ACCENT], width=0.5)
    for bar, rate in zip(bars, r):
        ax.text(bar.get_x() + bar.get_width() / 2, rate + 2.2, f"{rate:.1f}%",
                ha="center", fontsize=7.0, color=INK, fontweight="bold")
    ax.set_xticks([0, 1], [f"Segment 0\nn = {n[0]:,}", f"Segment 1\nn = {n[1]:,}"],
                  fontsize=6.2, linespacing=1.3)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.tick_params(axis="x", length=0, pad=2, labelsize=6.4)
    ax.tick_params(axis="y", labelsize=5.8)
    ax.set_ylabel("repurchase rate", fontsize=6.2)
    ax.grid(axis="y", alpha=0.18, linewidth=0.5)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.97, bottom=0.145)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def roc(path: Path) -> dict:
    """ROC curves on the 408 held-out customers for three MLP ablations."""
    from sklearn.metrics import roc_auc_score, roc_curve

    picks = [
        ("01_rfm", "RFM", PALE),
        ("02_rfm_behavior", "RFM + behaviour", "#5c93c4"),
        ("05_rfm_behavior_cluster_distances", "RFM + beh. + distance", WARM),
    ]
    fig, ax = plt.subplots(figsize=(3.44, 1.80))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=0.7, linestyle=(0, (3, 3)))
    out = {}
    for exp, label, colour in picks:
        pred = pd.read_csv(REPO / "outputs" / "mlp" / exp / "test_predictions.csv")
        fpr, tpr, _ = roc_curve(pred["y_true"], pred["probability"])
        auc = roc_auc_score(pred["y_true"], pred["probability"])
        out[exp] = round(float(auc), 4)
        ax.plot(fpr, tpr, color=colour, linewidth=1.15, label=f"{label}  {auc:.3f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.005)
    ax.set_xlabel("false positive rate", fontsize=6.2)
    ax.set_ylabel("true positive rate", fontsize=6.2)
    ax.tick_params(labelsize=5.8)
    ax.grid(alpha=0.16, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=5.7, loc="lower right", handlelength=1.4,
              borderpad=0.2, labelspacing=0.32)
    fig.subplots_adjust(left=0.135, right=0.985, top=0.975, bottom=0.175)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    pipeline(OUT / "fig_pipeline.png")
    aucs = ablation(OUT / "fig_ablation.png")
    clusters(OUT / "fig_clusters.png")
    rocs = roc(OUT / "fig_roc.png")
    print("ablation:", {k: round(v, 4) for k, v in aucs.items()})
    print("roc:", rocs)
    for p in sorted(OUT.glob("fig_*.png")):
        print(p.name, p.stat().st_size)
