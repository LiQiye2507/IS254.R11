"""Vẽ hình trang chẩn đoán (bản tiếng Anh) cho paper_en từ kết quả thật của DSSInferenceEngine.

Chạy: python 6.Report/figures/make_diagnosis_figure.py  -> figures/diagnosis_en.pdf
"""
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "5.DSS_system/api"))
from service import DSSInferenceEngine  # noqa: E402

STUDENT, MODULE, PRES, WEEK = 1456619, "AAA", "2013J", 8
r = DSSInferenceEngine.get_instance().predict_hybrid_dss(STUDENT, MODULE, PRES, WEEK)

# Nhãn tiếng Anh cho các yếu tố DBN (dashboard hiển thị tiếng Việt)
LABELS = {
    "click_S3": "VLE activity, weeks 5–8", "code_module": "Module", "age_band": "Age band",
    "highest_education": "Highest education", "imd_group": "Deprivation (IMD) group",
    "prev_attempts_bin": "Previous attempts", "disability": "Disability", "gender": "Gender",
}
VALUES = {"C0_None": "none", "High_60_100": "60–100%", "A Level or Equivalent": "A level or equiv.", "35-55": "35–55"}

missed = r["student_profile"]["missed_by_T"]
assert r["advisor_recommendations"][0].startswith("Bỏ nộp bài"), r["advisor_recommendations"]
advice = (f"Missed submissions: {missed} assessments are overdue by week {WEEK}. Contact the student directly "
          "(email/phone) to ask whether they intend to continue the module and explain extension options.")

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
fig = plt.figure(figsize=(7.0, 2.9))
fig.text(0.0, 0.985, "(a) Advisor suggestion", fontsize=8, fontweight="bold", va="top")
fig.text(0.006, 0.86, textwrap.fill(advice, 125), fontsize=7.5, color="#9b1c1c", va="center",
         bbox=dict(boxstyle="round,pad=0.45", fc="#fdecec", ec="#f3c2c2", lw=0.6))

ax1 = fig.add_axes([0.06, 0.12, 0.36, 0.56])
weeks = [p["week"] for p in r["weekly_trend"]]
probs = [p["prob_at_risk"] * 100 for p in r["weekly_trend"]]
ax1.plot(weeks, probs, marker="o", ms=3.5, lw=1.4, color="#2980b9", label="P(at-risk)")
ax1.axhline(r["high_threshold"] * 100, color="#e74c3c", ls="--", lw=0.9, label=f"High cut-off ({r['high_threshold']:.2f})")
ax1.axhline(r["low_threshold"] * 100, color="#27ae60", ls=":", lw=0.9, label=f"Low cut-off ({r['low_threshold']:.2f})")
ax1.set(xlim=(1, WEEK), ylim=(0, 102), xlabel="Week", ylabel="Risk probability (%)")
ax1.set_title("(b) Weekly risk trajectory (LSTM)", fontsize=8, fontweight="bold", loc="left")
ax1.grid(lw=0.3, color="#cccccc")
ax1.legend(frameon=False, fontsize=7, loc="upper left")

ax2 = fig.add_axes([0.70, 0.12, 0.29, 0.56])
items = r["dbn_explanations"][::-1]
names = [f"{LABELS.get(it['factor'], it['factor'])} = {VALUES.get(it['value'], it['value'])}" for it in items]
deltas = [it["delta_prob"] * 100 for it in items]
bars = ax2.barh(names, deltas, height=0.55, color=["#e74c3c" if d > 0 else "#27ae60" for d in deltas])
ax2.axvline(0, color="black", lw=0.6)
for b, d in zip(bars, deltas):
    ax2.text(d + (0.6 if d >= 0 else -0.6), b.get_y() + b.get_height() / 2, f"{d:+.1f}%".replace("-", "−"),
             va="center", ha="left" if d >= 0 else "right", fontsize=7)
ax2.set_xlim(min(deltas) - 9, max(deltas) + 7)
ax2.set_xlabel(r"$\Delta P$ (percentage points)")
ax2.set_title(r"(c) DBN explanation ($\Delta P$)", fontsize=8, fontweight="bold", loc="left")
ax2.tick_params(axis="y", length=0, labelsize=7)

fig.savefig(OUT / "diagnosis_en.pdf", bbox_inches="tight")
fig.savefig(OUT / "diagnosis_en.png", dpi=200, bbox_inches="tight")
print("saved", OUT / "diagnosis_en.pdf")
