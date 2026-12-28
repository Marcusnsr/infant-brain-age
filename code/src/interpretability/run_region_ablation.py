"""
Brain-Region Ablation / Lesioning Study - 3 fill-value configurations.

For every test subject and every BabySeg brain region the region voxels
are set to a fill value and the model is queried.  Three fill values are
tested in a SINGLE forward-pass collection loop:

  fill_0    -> 0.0            (background / "black" - post-normalisation default)
  fill_max  -> img.max()      (maximum signal in that subject's image / "white")
  fill_mean -> brain-mean     (mean of non-zero voxels - post-normalisation ~ 0)

For each fill configuration the following outputs are produced:
  full_set/  - all 24 test subjects combined
  age_bins/  - quartile-based age bins (~ 6 subjects each) + cross-bin comparison

Plots produced per fill config
Full set
  scatter/pred_age_vs_true_age_by_region.png   (top-5 + forced 4th Ventricle)
  scatter/pred_shift_lines_by_region.png
  scatter/importance_vs_volume.png
  scatter/pred_age_per_top10_regions.png       (NEW: grid of true-age vs pred plots)
  scatter/region_effect_<name>.png             (per-region, top-6)
  rankings/region_ablation_importance.png
  heatmaps/ablation_subject_region_heatmap.png
  effects/signed_effect_of_ablation.png
  effects/age_stratified_ablation.png
  effects/mean_pred_after_ablation.png
  statistics/ablation_raw.csv
  statistics/region_ablation_summary.csv

Age bins (per bin)
  rankings/  bin_<n>_importance.png
  statistics/  bin_<n>_summary.csv

Age bins (cross-bin)
  cross_bin/region_importance_heatmap.png
  cross_bin/top_region_trajectories.png
  cross_bin/region_rank_comparison.png
  cross_bin/spearman_age_correlation.png
  cross_bin/cross_bin_statistics.csv

Cross-fill comparison (top level)
  cross_fill_comparison/top_regions_comparison.png
  cross_fill_comparison/comparison_summary.csv

Run from repo root:
    python -m src.interpretability.run_region_ablation
"""

import os
import warnings
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from scipy.stats import spearmanr, pearsonr, ttest_1samp, kruskal
from tqdm import tqdm

import torch

warnings.filterwarnings("ignore")

from .config import (
    OUTPUT_DIR, DEVICE, INPUT_SHAPE,
    ACTIVE_CONFIGS, set_active_config,
    BRAIN_LABEL_IDS, REGION_LABELS, REGION_COLOURS, REGION_MARKERS,
    FILL_CONFIGS, TOP_N_SCATTER, AGE_BIN_N,
)
import src.interpretability.config as _cfg
from .model              import load_model
from .dataset            import make_loaders
from .segmentation_utils import load_segmentation_in_model_space

SAVE_BASE = os.path.join(OUTPUT_DIR, "region_ablation")
FORCED_REGIONS = [176]   # 4th Ventricle always shown in Plot A


# Directory helpers
def _makedirs(base, *parts):
    p = os.path.join(base, *parts)
    os.makedirs(p, exist_ok=True)
    return p


def _init_fill_dirs(fill_key: str) -> dict:
    base = os.path.join(SAVE_BASE, fill_key)
    dirs = {}
    for section in ("full_set", "age_bins"):
        for sub in ("scatter", "rankings", "heatmaps", "effects", "statistics"):
            dirs[f"{section}/{sub}"] = _makedirs(base, section, sub)
    dirs["cross_bin"] = _makedirs(base, "age_bins", "cross_bin")
    return dirs


# Ablation helpers
@torch.no_grad()
def _predict(model, img_tensor: torch.Tensor) -> float:
    return model(img_tensor.to(DEVICE)).item()


def _make_fill_values(img_np: np.ndarray) -> dict:
    """Return per-subject fill values for the three configurations."""
    brain = img_np[img_np != 0]
    return {
        "fill_0":    0.0,
        "fill_max":  float(brain.max()) if brain.size > 0 else 0.0,
        "fill_mean": float(brain.mean()) if brain.size > 0 else 0.0,
    }


def _ablate(img_np: np.ndarray, seg: np.ndarray,
            label_id: int, fill_value: float) -> torch.Tensor:
    ablated = img_np.copy()
    ablated[seg == label_id] = fill_value
    return torch.tensor(ablated, dtype=torch.float32).unsqueeze(0).unsqueeze(0)


# Age-bin helpers
def _make_age_bins(ages_arr: np.ndarray, n_bins: int = AGE_BIN_N):
    """Fixed myelination-stage age bins aligned with NIBS-CP / HIM analysis."""
    boundaries = np.array([0.0, 25.0, 33.0, 41.0, 52.0])
    bins = []
    for i, (lo, hi) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        label = f"bin{i+1}_{lo:.0f}w-{hi:.0f}w"
        bins.append((label, lo, hi))
    return bins, boundaries


def _bin_subjects(ages_arr: np.ndarray, bins):
    """Return dict bin_label -> array of subject indices."""
    result = {}
    for i, (label, lo, hi) in enumerate(bins):
        if i == len(bins) - 1:
            idx = np.where((ages_arr >= lo) & (ages_arr <= hi))[0]
        else:
            idx = np.where((ages_arr >= lo) & (ages_arr < hi))[0]
        result[label] = idx
    return result


# Data collection  (single pass - all fill configs together)
def collect_ablation_data(model, brain_age_system, df_test, test_loader):
    """
    One pass over the test set; collect ablation records for all 3 fill configs.

    Returns
    records_by_fill : dict  fill_key -> list of record dicts
    baseline        : dict  subj_id -> baseline prediction
    true_ages       : dict  subj_id -> true age
    """
    fill_keys = [fk for fk, _ in FILL_CONFIGS]
    records_by_fill = {fk: [] for fk in fill_keys}
    baseline  = {}
    true_ages = {}
    seg_found = 0

    for (img, age, sex, path), row in tqdm(
            zip(test_loader, df_test.itertuples()),
            total=len(df_test), desc="Region ablation (all fills)"):

        img     = img.to(DEVICE)
        img_np  = img.squeeze().cpu().numpy()
        age_val = age.item()
        fname   = os.path.basename(path[0])
        subj_id = fname.replace("_T1w.nii.gz", "")

        pred_base         = _predict(model, img)
        baseline[subj_id] = pred_base
        true_ages[subj_id] = age_val

        df_row = df_test.loc[row.Index]
        seg_96 = load_segmentation_in_model_space(df_row, path[0])
        if seg_96 is None:
            print(f"  [WARN] No seg for {fname}")
            seg_96 = np.zeros(INPUT_SHAPE, dtype=np.int32)
        else:
            seg_found += 1

        region_vols = {lid: int((seg_96 == lid).sum()) for lid in BRAIN_LABEL_IDS}
        fill_vals   = _make_fill_values(img_np)

        for fk in fill_keys:
            fv = fill_vals[fk]
            for lid in BRAIN_LABEL_IDS:
                if region_vols[lid] == 0:
                    continue
                pred_abl = _predict(model, _ablate(img_np, seg_96, lid, fv))
                delta    = pred_abl - pred_base
                records_by_fill[fk].append({
                    "subject":       subj_id,
                    "true_age":      age_val,
                    "pred_baseline": pred_base,
                    "label_id":      lid,
                    "region_name":   REGION_LABELS.get(lid, f"Label_{lid}"),
                    "pred_ablated":  pred_abl,
                    "delta":         delta,
                    "abs_delta":     abs(delta),
                    "region_vol":    region_vols[lid],
                })

    print(f"\nSegmentation found for {seg_found}/{len(df_test)} subjects.")
    return records_by_fill, baseline, true_ages


# Region summary table
def _region_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-region statistics + one-sample t-test."""
    rs = (
        df.groupby(["label_id", "region_name"])
        .agg(
            n_subjects      = ("subject",    "count"),
            abs_delta_mean  = ("abs_delta",  "mean"),
            abs_delta_std   = ("abs_delta",  "std"),
            delta_mean      = ("delta",      "mean"),
            delta_std       = ("delta",      "std"),
            region_vol_mean = ("region_vol", "mean"),
        )
        .reset_index()
        .sort_values("abs_delta_mean", ascending=False)
    )
    # One-sample t-test |Δpred| > 0
    pvals = []
    for lid in rs["label_id"]:
        vals = df.loc[df["label_id"] == lid, "abs_delta"].values
        if len(vals) >= 2:
            _, p = ttest_1samp(vals, 0.0, alternative="greater")
        else:
            p = np.nan
        pvals.append(p)
    rs["p_value"] = pvals
    return rs


# Full-set plots
def _plot_A(df, region_summary, baseline, true_ages, dirs, fill_name):
    """Scatter pred age vs true age for top-(N-1) + forced 4th Ventricle."""
    top_base = region_summary.head(TOP_N_SCATTER - 1)["label_id"].tolist()
    for forced in FORCED_REGIONS:
        if forced not in top_base:
            top_base.append(forced)
    top_regions = top_base

    top_names   = {lid: REGION_LABELS.get(lid, f"Label_{lid}") for lid in top_regions}
    subj_ids    = list(true_ages.keys())
    base_ages   = [baseline[s] for s in subj_ids]
    true_vals   = [true_ages[s] for s in subj_ids]
    all_ages    = list(true_ages.values())
    lo, hi      = min(all_ages) - 2, max(all_ages) + 2

    fig, ax = plt.subplots(figsize=(10, 9))
    ax.set_title(
        f"Predicted Age vs True Age - Region Ablation\n"
        f"(top-{TOP_N_SCATTER - 1} regions + 4th Ventricle | {fill_name})",
        fontsize=13, fontweight="bold",
    )
    ax.scatter(true_vals, base_ages, c="silver", s=60, edgecolors="grey",
               linewidths=0.5, label="Baseline", zorder=2, alpha=0.7)
    for lid in top_regions:
        sub = df[df["label_id"] == lid]
        label = top_names[lid] + (" ★" if lid in FORCED_REGIONS else "")
        ax.scatter(sub["true_age"], sub["pred_ablated"],
                   c=REGION_COLOURS.get(lid, "#555"),
                   marker=REGION_MARKERS.get(lid, "o"),
                   s=65, edgecolors="k", linewidths=0.4,
                   label=f"{label} removed", zorder=3, alpha=0.85)
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.2, label="Identity")
    ax.set_xlabel("True Age (weeks)")
    ax.set_ylabel("Predicted Age (weeks)")
    ax.legend(fontsize=9, loc="upper left")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["full_set/scatter"],
                             "pred_age_vs_true_age_by_region.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


def _plot_A2(df, region_summary, baseline, true_ages, dirs, fill_name):
    """Shift lines for top-(N-1) + 4th Ventricle."""
    top_base = region_summary.head(TOP_N_SCATTER - 1)["label_id"].tolist()
    for forced in FORCED_REGIONS:
        if forced not in top_base:
            top_base.append(forced)
    top_regions = top_base
    top_names   = {lid: REGION_LABELS.get(lid, f"Label_{lid}") for lid in top_regions}
    subj_ids    = list(true_ages.keys())
    base_ages   = [baseline[s] for s in subj_ids]
    true_vals   = [true_ages[s] for s in subj_ids]
    all_ages    = list(true_ages.values())
    lo, hi      = min(all_ages) - 2, max(all_ages) + 2

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.set_title(
        f"Shift in Predicted Age When Region is Removed\n"
        f"({fill_name}; grey = baseline, colour = ablated)",
        fontsize=13, fontweight="bold",
    )
    for lid in top_regions:
        col = REGION_COLOURS.get(lid, "#555")
        mkr = REGION_MARKERS.get(lid, "o")
        sub = df[df["label_id"] == lid]
        for _, r in sub.iterrows():
            ax.plot([r["true_age"], r["true_age"]],
                    [r["pred_baseline"], r["pred_ablated"]],
                    color=col, linewidth=0.9, alpha=0.5, zorder=2)
            ax.scatter([r["true_age"]], [r["pred_ablated"]],
                       c=col, s=40, marker=mkr,
                       edgecolors="none", zorder=3, alpha=0.85)
    ax.scatter(true_vals, base_ages, c="silver", s=65, marker="o",
               edgecolors="grey", linewidths=0.5, label="Baseline", zorder=4)
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.3, label="Identity")
    legend_handles = (
        [mpatches.Patch(color="silver", label="Baseline")] +
        [plt.Line2D([0], [0], marker=REGION_MARKERS.get(lid, "o"),
                    color="w", markerfacecolor=REGION_COLOURS.get(lid, "#555"),
                    markersize=8, markeredgecolor="k", markeredgewidth=0.4,
                    label=top_names[lid] + (" ★" if lid in FORCED_REGIONS else "") + " removed")
         for lid in top_regions] +
        [plt.Line2D([0], [0], color="k", linestyle="--", label="Identity")]
    )
    ax.legend(handles=legend_handles, fontsize=9, loc="upper left")
    ax.set_xlabel("True Age (weeks)")
    ax.set_ylabel("Predicted Age (weeks)")
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["full_set/scatter"],
                             "pred_shift_lines_by_region.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


def _plot_G_new(df, region_summary, baseline, true_ages, dirs, fill_name):
    """
    NEW Plot G: 2×5 grid - per-subject true age vs predicted age after ablation
    for the top-10 most important regions.
    Each subplot shows baseline (grey) and ablated (colour) predictions.
    """
    top10   = region_summary.head(10)["label_id"].tolist()
    n_cols  = 5
    n_rows  = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 5.5 * n_rows))
    axes = np.array(axes).flatten()
    fig.suptitle(
        f"Per-Subject True Age vs Predicted Age - Top-10 Ablated Regions\n"
        f"({fill_name}; grey = baseline, colour = after ablation)",
        fontsize=14, fontweight="bold",
    )

    all_ages = sorted(true_ages.values())
    lo, hi   = min(all_ages) - 2, max(all_ages) + 2

    for i, lid in enumerate(top10):
        ax   = axes[i]
        sub  = df[df["label_id"] == lid]
        rname = REGION_LABELS.get(lid, f"Label_{lid}")
        col  = REGION_COLOURS.get(lid, "#888")
        mean_delta = sub["abs_delta"].mean()

        # Baseline
        ax.scatter(sub["true_age"], sub["pred_baseline"],
                   c="silver", s=55, edgecolors="grey", linewidths=0.4,
                   zorder=2, label="Baseline")
        # Ablated
        mkr = REGION_MARKERS.get(lid, "o")
        ax.scatter(sub["true_age"], sub["pred_ablated"],
                   c=col, s=55, marker=mkr, edgecolors="k", linewidths=0.4,
                   zorder=3, label="Ablated")
        # Arrows
        for _, r in sub.iterrows():
            ax.annotate("", xy=(r["true_age"], r["pred_ablated"]),
                        xytext=(r["true_age"], r["pred_baseline"]),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=0.8))
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.0, alpha=0.6)
        ax.set_title(f"{rname}\n|Δ|={mean_delta:.2f}w", fontsize=10)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel("True Age (w)", fontsize=9)
        ax.set_ylabel("Pred Age (w)", fontsize=9)
        if i == 0:
            ax.legend(fontsize=8, loc="upper left")

    for j in range(len(top10), len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(dirs["full_set/scatter"],
                             "pred_age_per_top10_regions.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


def _plot_B(df, region_summary, dirs, fill_name):
    """Scatter |Δpred| vs region volume + importance-per-voxel."""
    x = region_summary["region_vol_mean"].values
    y = region_summary["abs_delta_mean"].values
    nm = region_summary["region_name"].values
    lids = region_summary["label_id"].values
    cols = [REGION_COLOURS.get(int(l), "#888") for l in lids]

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    fig.suptitle(f"Region Importance vs Volume  ({fill_name})",
                 fontsize=15, fontweight="bold")

    for xi, yi, n, lid_i in zip(x, y, nm, lids):
        axes[0].scatter([xi], [yi], c=REGION_COLOURS.get(int(lid_i), "#888"),
                        marker=REGION_MARKERS.get(int(lid_i), "o"),
                        s=100, edgecolors="k", linewidths=0.5, zorder=3)
        axes[0].annotate(n, (xi, yi), fontsize=7.5, ha="left", va="bottom",
                         textcoords="offset points", xytext=(3, 3))
    if len(x) > 2:
        r, p = spearmanr(x, y)
        mv, bv = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 100)
        axes[0].plot(xs, mv*xs+bv, "r--", linewidth=1.3, alpha=0.7,
                     label=f"Trend  r={r:.2f}, p={p:.3f}")
        axes[0].set_title(f"Spearman r={r:.2f}, p={p:.3f}", fontsize=12)
        axes[0].legend()
    axes[0].set_xlabel("Mean region volume (voxels)")
    axes[0].set_ylabel("Mean |Δpred| (weeks)")

    y2 = y / (x + 1e-3)
    for xi, yi, n, lid_i in zip(x, y2, nm, lids):
        axes[1].scatter([xi], [yi], c=REGION_COLOURS.get(int(lid_i), "#888"),
                        marker=REGION_MARKERS.get(int(lid_i), "o"),
                        s=100, edgecolors="k", linewidths=0.5, zorder=3)
        axes[1].annotate(n, (xi, yi), fontsize=7.5, ha="left", va="bottom",
                         textcoords="offset points", xytext=(3, 3))
    axes[1].set_xlabel("Mean region volume (voxels)")
    axes[1].set_ylabel("|Δpred| per voxel (weeks/voxel)")
    axes[1].set_title("Importance per Voxel vs Volume", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["full_set/scatter"], "importance_vs_volume.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


def _plot_C(region_summary, dirs, fill_name):
    """Horizontal bar chart of mean |Δpred| per region (sorted)."""
    rs = region_summary.sort_values("abs_delta_mean", ascending=True)
    cols_bar = [REGION_COLOURS.get(int(l), "#888") for l in rs["label_id"]]
    fig, ax  = plt.subplots(figsize=(10, max(6, len(rs) * 0.44)))
    ax.barh(rs["region_name"], rs["abs_delta_mean"],
            xerr=rs["abs_delta_std"], color=cols_bar, edgecolor="k", linewidth=0.4,
            error_kw=dict(ecolor="black", capsize=3, linewidth=0.8))
    for i, (_, row_r) in enumerate(rs.iterrows()):
        if not np.isnan(row_r["p_value"]) and row_r["p_value"] < 0.05:
            ax.text(row_r["abs_delta_mean"] + row_r["abs_delta_std"] + 0.05,
                    i, "*", va="center", fontsize=13, color="red")
    ax.set_xlabel("Mean |Δpred| when region removed (weeks)")
    ax.set_title(f"Brain Region Ablation Importance\n"
                 f"(* p < 0.05 one-sample t-test | {fill_name})",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["full_set/rankings"],
                             "region_ablation_importance.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


def _plot_D(df, region_summary, dirs, fill_name):
    """Per-subject × per-region ablation heatmap."""
    subj_list   = df["subject"].unique().tolist()
    region_list = region_summary["label_id"].tolist()
    heat = np.full((len(region_list), len(subj_list)), np.nan)
    for ri, lid in enumerate(region_list):
        for si, subj in enumerate(subj_list):
            rows_s = df[(df["label_id"] == lid) & (df["subject"] == subj)]
            if len(rows_s):
                heat[ri, si] = rows_s["abs_delta"].values[0]

    fig, ax = plt.subplots(figsize=(max(13, len(subj_list) * 0.58),
                                    max(8, len(region_list) * 0.44)))
    im = ax.imshow(heat, cmap="YlOrRd", aspect="auto",
                   vmin=0, vmax=np.nanpercentile(heat, 95))
    ax.set_yticks(range(len(region_list)))
    ax.set_yticklabels([REGION_LABELS.get(l, f"Label_{l}") for l in region_list])
    ax.set_xticks(range(len(subj_list)))
    ax.set_xticklabels(
        [s.replace("BOBs_", "B").replace("Turesky_", "T") for s in subj_list],
        rotation=55, ha="right")
    ax.set_title(f"Ablation Importance per Subject × Region\n"
                 f"(|Δpred| weeks, sorted by mean | {fill_name})",
                 fontsize=13, fontweight="bold")
    plt.colorbar(im, ax=ax, label="|Δpred| (weeks)")
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["full_set/heatmaps"],
                             "ablation_subject_region_heatmap.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


def _plot_E(region_summary, dirs, fill_name):
    """Signed directional effect bar chart."""
    rs = region_summary.sort_values("delta_mean", ascending=True)
    cols_sig = ["#d73027" if v > 0 else "#4575b4" for v in rs["delta_mean"]]
    fig, ax  = plt.subplots(figsize=(10, max(6, len(rs) * 0.44)))
    ax.barh(rs["region_name"], rs["delta_mean"],
            xerr=rs["delta_std"], color=cols_sig, edgecolor="k", linewidth=0.4,
            error_kw=dict(ecolor="black", capsize=3, linewidth=0.8))
    ax.axvline(0, color="k", linewidth=1.2)
    ax.set_xlabel("Mean Δpred = pred_ablated − pred_baseline (weeks)")
    ax.set_title(f"Directional Effect of Region Removal\n"
                 f"(Red=OLDER, Blue=YOUNGER | {fill_name})",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["full_set/effects"],
                             "signed_effect_of_ablation.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


def _plot_F(df, region_summary, dirs, fill_name):
    """Age-stratified ablation importance (median split)."""
    median_age = df["true_age"].median()
    df = df.copy()
    df["age_group"] = df["true_age"].apply(
        lambda a: f"Younger (<{median_age:.1f}w)" if a < median_age
                  else f"Older (≥{median_age:.1f}w)"
    )
    strat = (
        df.groupby(["age_group", "region_name"])["abs_delta"]
        .mean().reset_index()
        .rename(columns={"abs_delta": "abs_delta_mean"})
    )
    groups       = sorted(strat["age_group"].unique())
    region_order = region_summary["region_name"].tolist()

    fig, axes = plt.subplots(
        1, len(groups),
        figsize=(9 * len(groups), max(7, len(region_order) * 0.42)), sharey=True)
    if len(groups) == 1:
        axes = [axes]
    fig.suptitle(f"Age-Stratified Ablation Importance  ({fill_name})",
                 fontsize=14, fontweight="bold")
    for ax, grp in zip(axes, groups):
        sub  = strat[strat["age_group"] == grp]
        sub  = sub.set_index("region_name").reindex(region_order).reset_index()
        lids = [next((l for l, n in REGION_LABELS.items() if n == nm), 0)
                for nm in sub["region_name"]]
        cols = [REGION_COLOURS.get(l, "#888") for l in lids]
        ax.barh(sub["region_name"], sub["abs_delta_mean"],
                color=cols, edgecolor="k", linewidth=0.4)
        ax.set_title(grp, fontsize=12)
        ax.set_xlabel("Mean |Δpred| (weeks)")
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["full_set/effects"],
                             "age_stratified_ablation.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


def _plot_H_individual(df, region_summary, baseline, true_ages, dirs, fill_name):
    """Individual scatter per top-N region (one PNG per region)."""
    all_ages = list(true_ages.values())
    for lid in region_summary.head(TOP_N_SCATTER)["label_id"]:
        sub    = df[df["label_id"] == lid]
        rname  = REGION_LABELS.get(lid, f"Label_{lid}")
        col    = REGION_COLOURS.get(lid, "#888")
        true_x = sub["true_age"].values
        pred_y = sub["pred_ablated"].values
        base_y = sub["pred_baseline"].values
        lo3 = min(min(all_ages) - 2, pred_y.min() - 2, base_y.min() - 2)
        hi3 = max(max(all_ages) + 2, pred_y.max() + 2, base_y.max() + 2)

        fig, ax = plt.subplots(figsize=(7, 7))
        ax.scatter(true_x, base_y, c="silver", s=70, edgecolors="grey",
                   linewidths=0.5, label="Baseline prediction", zorder=2)
        mkr = REGION_MARKERS.get(lid, "o")
        ax.scatter(true_x, pred_y, c=col, s=70, marker=mkr, edgecolors="k",
                   linewidths=0.5, label=f"After {rname} removed", zorder=3)
        for tx, by, ay in zip(true_x, base_y, pred_y):
            ax.annotate("", xy=(tx, ay), xytext=(tx, by),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0))
        ax.plot([lo3, hi3], [lo3, hi3], "k--", linewidth=1.3, label="Identity")
        ax.set_xlabel("True Age (weeks)")
        ax.set_ylabel("Predicted Age (weeks)")
        ax.set_title(f"Effect of Removing '{rname}'\n"
                     f"({fill_name}; arrows: baseline -> ablated)",
                     fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)
        safe = rname.replace(" ", "_").replace(".", "").replace("/", "_")
        plt.tight_layout()
        plt.savefig(
            os.path.join(dirs["full_set/scatter"], f"region_effect_{safe}.png"),
            dpi=150, bbox_inches="tight")
        plt.close()


def _plot_I(df, baseline, region_summary, dirs, fill_name):
    """Mean predicted age after ablation, sorted by deviation from baseline."""
    mean_pred_after = {
        lid: df[df["label_id"] == lid]["pred_ablated"].mean()
        for lid in BRAIN_LABEL_IDS if (df["label_id"] == lid).any()
    }
    base_mean   = np.mean(list(baseline.values()))
    sorted_lids = sorted(mean_pred_after,
                         key=lambda l: abs(mean_pred_after[l] - base_mean),
                         reverse=True)[:16]

    fig, ax = plt.subplots(figsize=(11, 7))
    x_pos = np.arange(len(sorted_lids))
    ax.bar(x_pos, [mean_pred_after[l] for l in sorted_lids],
           color=[REGION_COLOURS.get(l, "#888") for l in sorted_lids],
           edgecolor="k", linewidth=0.4, label="Mean pred after ablation")
    ax.axhline(base_mean, color="k", linewidth=1.8, linestyle="--",
               label=f"Baseline mean ({base_mean:.1f}w)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([REGION_LABELS.get(l, f"L{l}") for l in sorted_lids],
                       rotation=40, ha="right")
    ax.set_ylabel("Mean Predicted Age (weeks)")
    ax.set_title(f"Mean Predicted Age After Region Ablation\n"
                 f"(sorted by deviation from baseline | {fill_name})",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["full_set/effects"],
                             "mean_pred_after_ablation.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


def _print_ranking(region_summary, fill_name):
    print(f"\n{'='*72}")
    print(f"  RANKING - {fill_name}")
    print(f"{'='*72}")
    print(f"  {'Rank':<5} {'Region':<22} {'|Δpred| mean':>12} {'±SD':>8} "
          f"{'p-val':>8} {'Vol':>10}")
    print("  " + "-" * 72)
    for rank_i, row_r in enumerate(region_summary.itertuples(), 1):
        sig = "*" if (not np.isnan(row_r.p_value) and row_r.p_value < 0.05) else " "
        print(f"  {rank_i:<5} {row_r.region_name:<22} "
              f"{row_r.abs_delta_mean:>12.3f} ±{row_r.abs_delta_std:>6.3f} "
              f"{row_r.p_value if not np.isnan(row_r.p_value) else float('nan'):>8.4f}{sig} "
              f"{row_r.region_vol_mean:>10.0f}")
    print("  (* p < 0.05)")


# Age-bin analysis
def _run_age_bin_analysis(df: pd.DataFrame, fill_key: str, fill_name: str,
                          dirs: dict, bins, bin_subjects: dict):
    """
    Per-bin region importance statistics and comparison across bins.
    Also computes Spearman correlation of age vs importance per region.
    """
    bin_summaries = {}

    for label, lo, hi in bins:
        idx = bin_subjects[label]
        if len(idx) == 0:
            continue
        subjects_in_bin = df["subject"].unique()[idx]
        df_bin = df[df["subject"].isin(subjects_in_bin)]
        if df_bin.empty:
            continue

        rs_bin = _region_summary(df_bin)
        bin_summaries[label] = rs_bin

        # Per-bin ranking bar chart
        bin_dir = _makedirs(os.path.join(SAVE_BASE, fill_key), "age_bins", label)
        rs_sorted = rs_bin.sort_values("abs_delta_mean", ascending=True)
        cols_bar  = [REGION_COLOURS.get(int(l), "#888") for l in rs_sorted["label_id"]]
        n_subj = len(df_bin["subject"].unique())

        fig, ax = plt.subplots(figsize=(10, max(6, len(rs_sorted) * 0.42)))
        ax.barh(rs_sorted["region_name"], rs_sorted["abs_delta_mean"],
                xerr=rs_sorted["abs_delta_std"], color=cols_bar,
                edgecolor="k", linewidth=0.4,
                error_kw=dict(ecolor="black", capsize=3, linewidth=0.8))
        ax.set_xlabel("Mean |Δpred| when region removed (weeks)")
        ax.set_title(f"Region Importance - {label.replace('_', ' ')}\n"
                     f"(N={n_subj} subjects | {fill_name})",
                     fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(bin_dir, "region_importance.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()

        # CSV
        rs_bin.to_csv(os.path.join(bin_dir, "region_summary.csv"),
                      index=False, float_format="%.5f")

    if len(bin_summaries) < 2:
        return

    bin_labels   = [b[0] for b in bins if b[0] in bin_summaries]
    bin_names    = [f"{b[0].split('_')[1]}-{b[0].split('_')[2]}"
                    if len(b[0].split('_')) >= 3 else b[0]
                    for b in bins if b[0] in bin_summaries]
    all_regions  = [REGION_LABELS.get(l, f"Label_{l}") for l in BRAIN_LABEL_IDS]

    # Build importance matrix: regions × bins
    imp_matrix = np.full((len(BRAIN_LABEL_IDS), len(bin_labels)), np.nan)
    for bi, blbl in enumerate(bin_labels):
        rs  = bin_summaries[blbl]
        lut = dict(zip(rs["label_id"], rs["abs_delta_mean"]))
        for ri, lid in enumerate(BRAIN_LABEL_IDS):
            if lid in lut:
                imp_matrix[ri, bi] = lut[lid]

    #  Cross-bin heatmap: region × age bin
    fig, ax = plt.subplots(figsize=(max(9, len(bin_labels) * 2.5),
                                    max(8, len(BRAIN_LABEL_IDS) * 0.4)))
    im = ax.imshow(imp_matrix, cmap="YlOrRd", aspect="auto",
                   vmin=0, vmax=np.nanpercentile(imp_matrix, 95))
    ax.set_xticks(range(len(bin_labels)))
    ax.set_xticklabels([f"{lo:.0f}-{hi:.0f}w\n(N={len(bin_subjects[lbl])})"
                        for lbl, lo, hi in bins if lbl in bin_summaries],
                       fontsize=10)
    ax.set_yticks(range(len(all_regions)))
    ax.set_yticklabels(all_regions, fontsize=9)
    ax.set_xlabel("Age Bin")
    ax.set_ylabel("Brain Region")
    ax.set_title(f"Region Ablation Importance Across Age Bins\n({fill_name})",
                 fontsize=13, fontweight="bold")
    plt.colorbar(im, ax=ax, label="|Δpred| (weeks)")
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["cross_bin"], "region_importance_heatmap.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

    #  Top-region trajectories across age bins
    # Use global importance ranking to pick top-8 regions
    global_rank_lids = df.groupby("label_id")["abs_delta"].mean().sort_values(
        ascending=False).index.tolist()[:8]

    fig, ax = plt.subplots(figsize=(11, 7))
    x_pos   = np.arange(len(bin_labels))
    for lid in global_rank_lids:
        ri   = BRAIN_LABEL_IDS.index(lid) if lid in BRAIN_LABEL_IDS else None
        if ri is None:
            continue
        vals = imp_matrix[ri, :]
        ax.plot(x_pos, vals,
                marker=REGION_MARKERS.get(lid, "o"), linewidth=2.5,
                color=REGION_COLOURS.get(lid, "#888"),
                label=REGION_LABELS.get(lid, f"Label_{lid}"))
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{lo:.0f}-{hi:.0f}w"
                        for lbl, lo, hi in bins if lbl in bin_summaries],
                       fontsize=10)
    ax.set_xlabel("Age Bin")
    ax.set_ylabel("Mean |Δpred| (weeks)")
    ax.set_title(f"Top-8 Region Importance Trajectory Across Age Bins\n({fill_name})",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["cross_bin"], "top_region_trajectories.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

    #  Region rank comparison across bins
    rank_matrix = np.zeros_like(imp_matrix, dtype=float)
    for bi in range(len(bin_labels)):
        col = imp_matrix[:, bi]
        valid_mask = ~np.isnan(col)
        if valid_mask.sum() > 0:
            sorted_idx = np.argsort(col[valid_mask])[::-1]
            full_idx   = np.where(valid_mask)[0]
            for rank_pos, ri in enumerate(full_idx[sorted_idx]):
                rank_matrix[ri, bi] = rank_pos + 1

    fig, ax = plt.subplots(figsize=(max(9, len(bin_labels) * 2.5),
                                    max(8, len(BRAIN_LABEL_IDS) * 0.4)))
    # Use reversed colormap so rank=1 is dark
    im2 = ax.imshow(rank_matrix, cmap="RdYlGn_r", aspect="auto",
                    vmin=1, vmax=len(BRAIN_LABEL_IDS))
    ax.set_xticks(range(len(bin_labels)))
    ax.set_xticklabels([f"{lo:.0f}-{hi:.0f}w"
                        for lbl, lo, hi in bins if lbl in bin_summaries],
                       fontsize=10)
    ax.set_yticks(range(len(all_regions)))
    ax.set_yticklabels(all_regions, fontsize=9)
    ax.set_title(f"Region Importance Rank Across Age Bins\n"
                 f"(Rank 1 = most important | {fill_name})",
                 fontsize=13, fontweight="bold")
    plt.colorbar(im2, ax=ax, label="Rank (lower = more important)")
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["cross_bin"], "region_rank_comparison.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

    #  Spearman correlation: age vs importance per region (full test set)
    spearman_rows = []
    for lid in BRAIN_LABEL_IDS:
        sub = df[df["label_id"] == lid][["true_age", "abs_delta"]].dropna()
        if len(sub) < 3:
            spearman_rows.append({"label_id": lid, "region_name": REGION_LABELS.get(lid, ""),
                                  "spearman_r": np.nan, "spearman_p": np.nan})
            continue
        r, p = spearmanr(sub["true_age"], sub["abs_delta"])
        spearman_rows.append({"label_id": lid, "region_name": REGION_LABELS.get(lid, ""),
                               "spearman_r": r, "spearman_p": p})
    spearman_df = pd.DataFrame(spearman_rows).sort_values("spearman_r", key=abs, ascending=False)

    # Bar chart of Spearman r
    valid_sp = spearman_df.dropna(subset=["spearman_r"]).sort_values("spearman_r")
    colors_sp = ["#d73027" if r > 0 else "#4575b4" for r in valid_sp["spearman_r"]]
    fig, ax   = plt.subplots(figsize=(10, max(6, len(valid_sp) * 0.44)))
    bars = ax.barh(valid_sp["region_name"], valid_sp["spearman_r"],
                   color=colors_sp, edgecolor="k", linewidth=0.4)
    ax.axvline(0, color="k", linewidth=1.0)
    for i, (_, row_sp) in enumerate(valid_sp.iterrows()):
        if not np.isnan(row_sp["spearman_p"]) and row_sp["spearman_p"] < 0.05:
            ax.text(row_sp["spearman_r"] + 0.02 * np.sign(row_sp["spearman_r"]),
                    i, "*", va="center", fontsize=12, color="k")
    ax.set_xlabel("Spearman r  (age vs. |Δpred|)")
    ax.set_title(f"Age-Importance Correlation per Region\n"
                 f"(Red=more important with age | {fill_name}; * p<0.05)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["cross_bin"], "spearman_age_correlation.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

    #  Kruskal-Wallis test across bins
    kw_rows = []
    for lid in BRAIN_LABEL_IDS:
        groups = [
            df[df["subject"].isin(df["subject"].unique()[bin_subjects[lbl]])
              & (df["label_id"] == lid)]["abs_delta"].values
            for lbl, _, _ in bins if lbl in bin_summaries
        ]
        groups = [g for g in groups if len(g) >= 2]
        if len(groups) >= 2:
            try:
                stat, p = kruskal(*groups)
            except Exception:
                stat, p = np.nan, np.nan
        else:
            stat, p = np.nan, np.nan
        kw_rows.append({"label_id": lid, "region_name": REGION_LABELS.get(lid, ""),
                        "kw_stat": stat, "kw_p": p})
    kw_df = pd.DataFrame(kw_rows)

    #  Save cross-bin statistics CSV
    cross_df = spearman_df.merge(kw_df, on=["label_id", "region_name"])
    cross_df["significant_age_trend"] = (
        cross_df["spearman_p"].fillna(1) < 0.05
    ).map({True: "Yes", False: "No"})
    cross_df["significant_age_effect"] = (
        cross_df["kw_p"].fillna(1) < 0.05
    ).map({True: "Yes", False: "No"})
    cross_df.to_csv(
        os.path.join(dirs["cross_bin"], "cross_bin_statistics.csv"),
        index=False, float_format="%.5f")

    # Print significant findings
    sig = cross_df[cross_df["significant_age_trend"] == "Yes"]
    if not sig.empty:
        print(f"\n  Regions with significant age-importance correlation ({fill_name}):")
        for _, r in sig.iterrows():
            print(f"    {r['region_name']:<22}  r={r['spearman_r']:.3f}, p={r['spearman_p']:.4f}")


# Cross-fill comparison
def _run_cross_fill_comparison(all_region_summaries: dict):
    """Compare mean |Δpred| for top-10 regions across the 3 fill configs."""
    cfc_dir = _makedirs(SAVE_BASE, "cross_fill_comparison")
    fill_keys   = list(all_region_summaries.keys())
    fill_labels = [lab for _, lab in FILL_CONFIGS]

    # Build top-10 regions from fill_0 as reference
    ref_rs = all_region_summaries[fill_keys[0]]
    top10_lids = ref_rs.head(10)["label_id"].tolist()
    top10_names = [REGION_LABELS.get(l, f"Label_{l}") for l in top10_lids]

    # Importance per fill per region
    imp_data = {}
    for fk in fill_keys:
        rs  = all_region_summaries[fk]
        lut = dict(zip(rs["label_id"], rs["abs_delta_mean"]))
        imp_data[fk] = [lut.get(lid, np.nan) for lid in top10_lids]

    x     = np.arange(len(top10_lids))
    width = 0.25
    colors_fill = ["#4393c3", "#d6604d", "#74c476"]

    fig, ax = plt.subplots(figsize=(14, 7))
    for i, (fk, fl) in enumerate(zip(fill_keys, fill_labels)):
        vals = imp_data[fk]
        ax.bar(x + (i - 1) * width, vals, width,
               label=fl, color=colors_fill[i], edgecolor="k", linewidth=0.4,
               alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(top10_names, rotation=30, ha="right")
    ax.set_ylabel("Mean |Δpred| (weeks)")
    ax.set_title("Cross-Fill Comparison - Top-10 Regions by Ablation Importance\n"
                 "(from Fill=0 ranking)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(cfc_dir, "top_regions_comparison.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

    # Summary CSV
    rows = []
    for lid, rname in zip(top10_lids, top10_names):
        row = {"label_id": lid, "region_name": rname}
        for fk, fl in zip(fill_keys, fill_labels):
            rs  = all_region_summaries[fk]
            lut = dict(zip(rs["label_id"], rs["abs_delta_mean"]))
            row[fk + "_mean_abs_delta"] = lut.get(lid, np.nan)
        rows.append(row)
    pd.DataFrame(rows).to_csv(
        os.path.join(cfc_dir, "comparison_summary.csv"),
        index=False, float_format="%.5f")
    print(f"\n  Cross-fill comparison saved to: {cfc_dir}/")


# Per-fill analysis orchestration
def _analyse_fill(fill_key: str, fill_name: str,
                  df: pd.DataFrame, baseline: dict, true_ages: dict,
                  bins, bin_subjects: dict):
    """Run all analyses for one fill configuration."""
    print(f"\n{'='*65}")
    print(f"  Analysing: {fill_name}")
    print(f"{'='*65}")

    dirs = _init_fill_dirs(fill_key)
    rs   = _region_summary(df)

    # Save raw data and summary
    df.to_csv(os.path.join(dirs["full_set/statistics"], "ablation_raw.csv"),
              index=False, float_format="%.4f")
    rs.to_csv(os.path.join(dirs["full_set/statistics"], "region_ablation_summary.csv"),
              index=False, float_format="%.5f")

    _print_ranking(rs, fill_name)

    # Plots
    _plot_A(df, rs, baseline, true_ages, dirs, fill_name)
    _plot_A2(df, rs, baseline, true_ages, dirs, fill_name)
    _plot_B(df, rs, dirs, fill_name)
    _plot_C(rs, dirs, fill_name)
    _plot_D(df, rs, dirs, fill_name)
    _plot_E(rs, dirs, fill_name)
    _plot_F(df, rs, dirs, fill_name)
    _plot_G_new(df, rs, baseline, true_ages, dirs, fill_name)
    _plot_H_individual(df, rs, baseline, true_ages, dirs, fill_name)
    _plot_I(df, baseline, rs, dirs, fill_name)

    # Age-bin analysis
    _run_age_bin_analysis(df, fill_key, fill_name, dirs, bins, bin_subjects)

    print(f"    {fill_name} complete -> {os.path.join(SAVE_BASE, fill_key)}/")
    return rs


# Main
def main():
    for config_key in ACTIVE_CONFIGS:
        set_active_config(config_key)
        _main_impl()


def _main_impl():
    global OUTPUT_DIR, SAVE_BASE
    OUTPUT_DIR = _cfg.OUTPUT_DIR
    SAVE_BASE  = os.path.join(OUTPUT_DIR, "region_ablation")

    (df_test, test_ds, test_loader, *_) = make_loaders()
    brain_age_system, model = load_model()

    # Compute age bins from the test-set distribution
    ages_arr = df_test["corrected_age_weeks"].values
    bins, boundaries = _make_age_bins(ages_arr)
    bin_subjects_map = _bin_subjects(ages_arr, bins)
    print("\nAge bins (quartile-based):")
    for lbl, lo, hi in bins:
        n = len(bin_subjects_map[lbl])
        print(f"  {lbl}:  {n} subjects  ({lo:.1f}-{hi:.1f}w)")

    #  Single-pass data collection for all 3 fill configs
    print("\nCollecting ablation data (single pass, all fill configs) ...")
    records_by_fill, baseline, true_ages = collect_ablation_data(
        model, brain_age_system, df_test, test_loader
    )

    #  Analyse each fill config
    all_region_summaries = {}
    for fill_key, fill_name in FILL_CONFIGS:
        df_fill = pd.DataFrame(records_by_fill[fill_key])
        rs = _analyse_fill(fill_key, fill_name, df_fill,
                           baseline, true_ages, bins, bin_subjects_map)
        all_region_summaries[fill_key] = rs

    #  Cross-fill comparison
    print("\nBuilding cross-fill comparison ...")
    _run_cross_fill_comparison(all_region_summaries)

    print(f"\n  All region-ablation analyses complete.  Outputs -> {SAVE_BASE}")


if __name__ == "__main__":
    main()
