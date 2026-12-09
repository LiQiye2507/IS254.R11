"""Vẽ hình kết quả cho bài báo từ 4.Model_training/results/benchmark_summary.csv.

Chạy: python 6.Report/figures/make_figures.py  -> figures/auc_ece_by_week.pdf
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

df = pd.read_csv(ROOT / "4.Model_training/results/benchmark_summary.csv")

# Màu + marker + kiểu nét riêng cho từng mô hình để in trắng đen vẫn phân biệt được
STYLE = {
    "DBN":         ("DBN (5-tier)",  "#257de0", "o", "-"),
    "LSTM":        ("Masked LSTM",   "#f47230", "s", "-"),
    "Hybrid":      ("Hybrid",        "#00b894", "^", "--"),
    "Baseline_RF": ("Random Forest", "#f2a600", "D", ":"),
    "Baseline_LR": ("Logistic Reg.", "#ee7fac", "v", "-."),
}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,
})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
panels = [("auc_roc", "AUC-ROC", "(a) AUC-ROC (higher is better)"),
          ("ece", "ECE", "(b) Expected calibration error (lower is better)")]

for ax, (col, ylabel, title) in zip(axes, panels):
    for key, (label, color, marker, ls) in STYLE.items():
        d = df[df["model"] == key].sort_values("week")
        ax.errorbar(d["week"], d[f"{col}_mean"], yerr=d[f"{col}_std"], label=label,
                    color=color, marker=marker, ls=ls, lw=1.2, ms=4, capsize=2, elinewidth=0.6)
    ax.set_xticks(sorted(df["week"].unique()))
    ax.set_xlabel("Prediction week $T$")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=8)
    ax.grid(axis="y", lw=0.3, color="#cccccc")

axes[0].legend(frameon=False, loc="lower right", fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "auc_ece_by_week.pdf", bbox_inches="tight")
fig.savefig(OUT / "auc_ece_by_week.png", dpi=200, bbox_inches="tight")
print("saved", OUT / "auc_ece_by_week.pdf")
