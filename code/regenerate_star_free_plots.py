"""
Regenerates the three ablation/Spearman plots that contained significance
asterisks (*), producing clean versions without any star notation.

Plots regenerated:
  latex/images/region_ablation_importance_fill0.png  (training data)
  latex/images/spearman_age_correlation.png           (training data)
  latex/images/cp_01_region_importance.png            (NIBS-CP cohort)

Data sources (pre-computed, no model re-run needed):
  interpretability_outputs/minmax_norm/region_ablation/fill_0/full_set/statistics/region_ablation_summary.csv
  interpretability_outputs/minmax_norm/region_ablation/fill_0/age_bins/cross_bin/cross_bin_statistics.csv
  cp_results/region_ablation/statistics/region_summary.csv
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

BASE    = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "latex", "images")

#  Region colour map (mirrors config.py)
REGION_LABELS = {
    2:   "L White Matter",  3:  "L Cortex",       4:  "L Lat. Ventricle",
    8:   "L Cerebellum",   10:  "L Thalamus",     11:  "L Caudate",
    16:  "Brainstem",      17:  "L Hippocampus",  18:  "L Amygdala",
    28:  "L VentralDC",    41:  "R White Matter", 42:  "R Cortex",
    43:  "R Lat. Ventricle", 47: "R Cerebellum",  49:  "R Thalamus",
    50:  "R Caudate",      53:  "R Hippocampus",  54:  "R Amygdala",
    60:  "R VentralDC",   169:  "Corpus Callosum",176: "4th Ventricle",
}
BRAIN_LABEL_IDS = list(REGION_LABELS.keys())
_base = list(mcolors.TABLEAU_COLORS.values()) + list(mcolors.CSS4_COLORS.values())
REGION_COLOURS = {lid: _base[i % len(_base)] for i, lid in enumerate(BRAIN_LABEL_IDS)}


# Plot 1 - Training data: Region Ablation Importance (fill = 0)
csv1 = os.path.join(BASE,
    "interpretability_outputs/minmax_norm/region_ablation/fill_0/"
    "full_set/statistics/region_ablation_summary.csv")
rs = pd.read_csv(csv1).sort_values("abs_delta_mean", ascending=True)
cols_bar = [REGION_COLOURS.get(int(l), "#888") for l in rs["label_id"]]

fig, ax = plt.subplots(figsize=(10, max(6, len(rs) * 0.44)))
ax.barh(rs["region_name"], rs["abs_delta_mean"],
        xerr=rs["abs_delta_std"], color=cols_bar, edgecolor="k", linewidth=0.4,
        error_kw=dict(ecolor="black", capsize=3, linewidth=0.8))
ax.set_xlabel("Mean |Δpred| when region removed (weeks)")
ax.set_title("Brain Region Ablation Importance\nFill = 0 (Background/Black)",
             fontsize=13, fontweight="bold")
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
out1 = os.path.join(OUT_DIR, "region_ablation_importance_fill0.png")
plt.savefig(out1, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out1}")


# Plot 2 - Training data: Spearman age-importance correlation
csv2 = os.path.join(BASE,
    "interpretability_outputs/minmax_norm/region_ablation/fill_0/"
    "age_bins/cross_bin/cross_bin_statistics.csv")
sp = pd.read_csv(csv2).dropna(subset=["spearman_r"]).sort_values("spearman_r")
colors_sp = ["#d73027" if r > 0 else "#4575b4" for r in sp["spearman_r"]]

fig, ax = plt.subplots(figsize=(10, max(6, len(sp) * 0.44)))
ax.barh(sp["region_name"], sp["spearman_r"],
        color=colors_sp, edgecolor="k", linewidth=0.4)
ax.axvline(0, color="k", linewidth=1.0)
ax.set_xlabel("Spearman r  (age vs. |Δpred|)")
ax.set_title("Age-Importance Correlation per Region\n"
             "(Red = more important with age | Fill = 0 (Background/Black))",
             fontsize=13, fontweight="bold")
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
out2 = os.path.join(OUT_DIR, "spearman_age_correlation.png")
plt.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out2}")


# Plot 3 - NIBS-CP: Region Ablation Importance
csv3 = os.path.join(BASE,
    "cp_results/region_ablation/statistics/region_summary.csv")
cp = pd.read_csv(csv3).sort_values("mean_abs_delta", ascending=True)

# Map region colours by region_id (same mapping as training plots)
cols_cp = [REGION_COLOURS.get(int(r), "#888") for r in cp["region_id"]]

fig, ax = plt.subplots(figsize=(10, max(6, len(cp) * 0.44)))
ax.barh(cp["region_name"], cp["mean_abs_delta"],
        xerr=cp["std_abs_delta"], color=cols_cp, edgecolor="k", linewidth=0.4,
        error_kw=dict(ecolor="black", capsize=3, linewidth=0.8))
ax.set_xlabel("Mean |ΔPredicted Age| (weeks)")
ax.set_title("Region Ablation Importance - All CP Subjects",
             fontsize=13, fontweight="bold")
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
out3 = os.path.join(OUT_DIR, "cp_01_region_importance.png")
plt.savefig(out3, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out3}")

print("\nAll three plots regenerated without significance stars.")
