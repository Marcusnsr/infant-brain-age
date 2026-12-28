"""
Three figures:

1.  **Scatter plot** - Mean voxel intensity (y) vs corrected age (x)
    for Gray Matter and White Matter with trend lines.

2.  **Combined 3-row panel** (one figure per fill config):
      • Row 1 (4 cols):  Representative axial brain slice per age bin (0-1 norm)
      • Row 2 (4 cols):  Overlapping violin plots of WM (blue) and GM (orange)
                         intensity distributions, showing tissue-contrast change
      • Row 3 (spans all cols):  Top-8 region importance trajectory line plot
                                 across age bins, from pre-computed ablation CSVs

Run from repo root:
    python -m src.interpretability.plot_tissue_intensity_vs_age
"""

import os, glob, warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from tqdm import tqdm

warnings.filterwarnings("ignore")

from .config import (
    OUTPUT_DIR, DEVICE, INPUT_SHAPE,
    ACTIVE_CONFIGS, set_active_config,
    REGION_COLOURS, REGION_MARKERS, REGION_LABELS,
    BRAIN_LABEL_IDS, AGE_BIN_N, FILL_CONFIGS,
)
import src.interpretability.config as _cfg
from .dataset import make_loaders
from .segmentation_utils import load_segmentation_in_model_space

# Label IDs for the two tissue classes
GM_LIDS = [3, 42]    # L Cortex, R Cortex
WM_LIDS = [2, 41]    # L White Matter, R White Matter

SAVE_DIR       = os.path.join(OUTPUT_DIR, "tissue_intensity")
ABLATION_BASE  = os.path.join(OUTPUT_DIR, "region_ablation")
TOP_K          = 8     # regions to show in row 3


# Age-bin helpers
def _make_age_bins(ages_arr, n_bins=AGE_BIN_N):
    pcts = np.linspace(0, 100, n_bins + 1)
    boundaries = np.percentile(ages_arr, pcts)
    bins = []
    for i, (lo, hi) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        bins.append((f"bin{i+1}", lo, hi))
    return bins


def _assign_bin(age_val, bins):
    for i, (label, lo, hi) in enumerate(bins):
        if i == len(bins) - 1:
            if lo <= age_val <= hi:
                return label
        else:
            if lo <= age_val < hi:
                return label
    return bins[-1][0]


# Normalise a 3-D volume to [0, 1]
def _norm01(vol):
    mn, mx = vol.min(), vol.max()
    return (vol - mn) / (mx - mn + 1e-8)


# Load ablation per-bin CSVs
def _load_ablation_bins(fill_key):
    """
    Return dict  bin_label -> DataFrame(region_summary)
    sorted by abs_delta_mean descending.
    Bin directories are discovered by globbing.
    """
    base = os.path.join(ABLATION_BASE, fill_key, "age_bins")
    if not os.path.isdir(base):
        return {}
    result = {}
    for d in sorted(glob.glob(os.path.join(base, "bin*"))):
        csv_path = os.path.join(d, "region_summary.csv")
        if not os.path.isfile(csv_path):
            continue
        bin_label = os.path.basename(d)          # e.g. "bin1_10w-24w"
        short     = bin_label.split("_", 1)[0]   # e.g. "bin1"
        df = pd.read_csv(csv_path)
        df = df.sort_values("abs_delta_mean", ascending=False)
        result[short] = df
    return result


# Data collection
def _collect(df_all, full_loader):
    records = []
    skipped = 0

    for (img, age, sex, path), row in tqdm(
            zip(full_loader, df_all.itertuples()),
            total=len(df_all), desc="Tissue intensity extraction"):

        img_np  = img.squeeze().cpu().numpy()
        age_val = age.item()

        df_row = df_all.loc[row.Index]
        seg_96 = load_segmentation_in_model_space(df_row, path[0])
        if seg_96 is None:
            skipped += 1
            continue

        gm_mask = np.isin(seg_96, GM_LIDS)
        wm_mask = np.isin(seg_96, WM_LIDS)
        if gm_mask.sum() < 10 or wm_mask.sum() < 10:
            skipped += 1
            continue

        img_01 = _norm01(img_np)
        D = img_01.shape[0]

        records.append({
            "age":        age_val,
            "gm_vals":    img_01[gm_mask],
            "wm_vals":    img_01[wm_mask],
            "gm_mean":    float(img_01[gm_mask].mean()),
            "wm_mean":    float(img_01[wm_mask].mean()),
            "gm_mean_raw": float(img_np[gm_mask].mean()),
            "wm_mean_raw": float(img_np[wm_mask].mean()),
            "axial":      img_01[D // 2, :, :],
        })

    print(f"\nUsable subjects: {len(records)}  (skipped {skipped})")
    return records


# Plot 1 - Scatter: mean intensity vs age
def _plot_scatter(records):
    ages = np.array([r["age"]          for r in records])
    gm   = np.array([r["gm_mean_raw"] for r in records])
    wm   = np.array([r["wm_mean_raw"] for r in records])

    gm_poly = np.poly1d(np.polyfit(ages, gm, 2))
    wm_poly = np.poly1d(np.polyfit(ages, wm, 2))
    xs = np.linspace(ages.min(), ages.max(), 200)

    gm_c, wm_c = "#636363", "#bdbdbd"

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(ages, gm, c=gm_c, s=50, alpha=0.6, edgecolors="k",
               linewidths=0.3, zorder=3, label="Gray Matter (L+R Cortex)")
    ax.scatter(ages, wm, c=wm_c, s=50, alpha=0.6, edgecolors="k",
               linewidths=0.3, zorder=3, label="White Matter (L+R WM)")
    ax.plot(xs, gm_poly(xs), color=gm_c, lw=2.5, zorder=4, label="GM trend")
    ax.plot(xs, wm_poly(xs), color=wm_c, lw=2.5, zorder=4, label="WM trend")
    ax.set_xlabel("Corrected Age (weeks)")
    ax.set_ylabel("Mean Voxel Intensity (after normalisation)")
    ax.set_title("Tissue Intensity vs Age\n"
                 "Gray Matter (Cortex) and White Matter",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="best")
    plt.tight_layout()
    out = os.path.join(SAVE_DIR, "tissue_intensity_vs_age.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   scatter -> {out}")


# Plot 2 - Combined 3-row × 4-col panel  (one per fill config)
def _plot_combined_panel(records, bins, fill_key, fill_name):
    """
    3 visual rows:
      Row 0  (4 cols)  axial brain slice per age bin
      Row 1  (4 cols)  overlapping violin WM / GM
      Row 2  (spans all cols)  trajectory line plot of top-8 region importance
    """
    import matplotlib.gridspec as gridspec

    n_bins = len(bins)

    # Assign records to bins
    bin_recs = {b[0]: [] for b in bins}
    for r in records:
        bl = _assign_bin(r["age"], bins)
        bin_recs[bl].append(r)

    # Load ablation data for row 3
    abl_bins = _load_ablation_bins(fill_key)

    # Determine global top-8 by averaging importance across bins
    if abl_bins:
        merged = pd.concat(abl_bins.values(), ignore_index=True)
        global_top = (merged.groupby("label_id")["abs_delta_mean"]
                      .mean().sort_values(ascending=False)
                      .head(TOP_K).index.tolist())
    else:
        global_top = []

    wm_col = "#6baed6"
    gm_col = "#fdae6b"

    #  Build figure with GridSpec: rows 0-1 have n_bins cols, row 2 spans all
    fig = plt.figure(figsize=(4.8 * n_bins, 15))
    gs  = gridspec.GridSpec(3, n_bins, figure=fig,
                            height_ratios=[0.8, 1.0, 1.2],
                            hspace=0.30, wspace=0.25)

    fig.suptitle(
        f"Tissue Contrast & Region Importance Across Age Bins\n({fill_name})",
        fontsize=16, fontweight="bold", y=1.01,
    )

    #  Rows 0 & 1: per-bin axes
    col_axes_row0 = []          # keep references for alignment
    for ci, (bin_label, lo, hi) in enumerate(bins):
        recs   = bin_recs[bin_label]
        n_subj = len(recs)

        ax_img = fig.add_subplot(gs[0, ci])
        col_axes_row0.append(ax_img)
        ax_vio = fig.add_subplot(gs[1, ci])

        # Row 0: axial slice
        if n_subj > 0:
            bin_ages = np.array([r["age"] for r in recs])
            med_idx  = np.argmin(np.abs(bin_ages - np.median(bin_ages)))
            ax_img.imshow(np.rot90(recs[med_idx]["axial"]),
                          cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax_img.axis("off")
        ax_img.set_title(f"{lo:.0f}-{hi:.0f} w\n(N={n_subj})",
                         fontsize=12, fontweight="bold")

        # Row 1: overlapping violins
        if n_subj == 0:
            ax_vio.text(0.5, 0.5, "No data", transform=ax_vio.transAxes,
                        ha="center", va="center", color="grey")
        else:
            all_wm = np.concatenate([r["wm_vals"] for r in recs])
            all_gm = np.concatenate([r["gm_vals"] for r in recs])

            vp_wm = ax_vio.violinplot([all_wm], positions=[1],
                                       showmedians=True, showextrema=False)
            vp_gm = ax_vio.violinplot([all_gm], positions=[1],
                                       showmedians=True, showextrema=False)

            for body in vp_wm["bodies"]:
                body.set_facecolor(wm_col)
                body.set_edgecolor("k")
                body.set_linewidth(0.6)
                body.set_alpha(0.7)
            vp_wm["cmedians"].set_color(wm_col)
            vp_wm["cmedians"].set_linewidth(2.0)

            for body in vp_gm["bodies"]:
                body.set_facecolor(gm_col)
                body.set_edgecolor("k")
                body.set_linewidth(0.6)
                body.set_alpha(0.7)
            vp_gm["cmedians"].set_color(gm_col)
            vp_gm["cmedians"].set_linewidth(2.0)

        ax_vio.set_ylim(0, 1)
        ax_vio.set_xticks([])
        if ci == 0:
            ax_vio.set_ylabel("Intensity (0-1 Norm.)", fontsize=11)
            ax_vio.legend(
                handles=[mpatches.Patch(facecolor=wm_col, edgecolor="k",
                                        label="WM", alpha=0.7),
                         mpatches.Patch(facecolor=gm_col, edgecolor="k",
                                        label="GM", alpha=0.7)],
                fontsize=10, loc="upper right",
            )
        else:
            ax_vio.set_yticklabels([])

    #  Row 2: trajectory line plot spanning all columns
    ax_traj = fig.add_subplot(gs[2, :])   # span entire bottom row

    # Do tight_layout FIRST so all axes get their final positions
    plt.tight_layout()

    # Now read the actual column centers (in figure-fraction coords)
    # and convert to ax_traj data coords so the trajectory aligns
    fig.canvas.draw()
    col_centers_fig = []
    for ax_ref in col_axes_row0:
        bbox = ax_ref.get_position()          # Bbox in figure fractions
        col_centers_fig.append((bbox.x0 + bbox.x1) / 2.0)

    # Transform figure-fraction x -> trajectory data x
    inv_data  = ax_traj.transData.inverted()
    x_aligned = []
    for fx in col_centers_fig:
        display_pt = fig.transFigure.transform((fx, 0.0))
        data_pt    = inv_data.transform(display_pt)
        x_aligned.append(data_pt[0])
    x_aligned = np.array(x_aligned)

    x_ticks = [f"{lo:.0f}-{hi:.0f}w" for _, lo, hi in bins]

    if abl_bins and global_top:
        bin_labels_sorted = [b[0] for b in bins]

        for lid in global_top:
            vals = []
            for bl in bin_labels_sorted:
                if bl in abl_bins:
                    lut = dict(zip(abl_bins[bl]["label_id"],
                                   abl_bins[bl]["abs_delta_mean"]))
                    vals.append(lut.get(lid, np.nan))
                else:
                    vals.append(np.nan)
            ax_traj.plot(
                x_aligned, vals,
                marker=REGION_MARKERS.get(lid, "o"),
                linewidth=2.5, markersize=8,
                color=REGION_COLOURS.get(lid, "#888"),
                label=REGION_LABELS.get(lid, f"Label_{lid}"),
            )

        ax_traj.set_xticks(x_aligned)
        ax_traj.set_xticklabels(x_ticks, fontsize=11)
        ax_traj.set_xlabel("Age Bin", fontsize=12)
        ax_traj.set_ylabel("Mean |Δpred| (weeks)", fontsize=12)
        ax_traj.set_title(
            f"Top-{TOP_K} Region Importance Trajectory Across Age Bins",
            fontsize=13, fontweight="bold")
        ax_traj.legend(fontsize=9, bbox_to_anchor=(1.01, 1), loc="upper left")
        # Pad x-limits so lines don't touch the edges
        margin = (x_aligned[-1] - x_aligned[0]) * 0.08
        ax_traj.set_xlim(x_aligned[0] - margin, x_aligned[-1] + margin)
    else:
        ax_traj.text(0.5, 0.5,
                     "No ablation data found.\n"
                     "Run region ablation first.",
                     transform=ax_traj.transAxes,
                     ha="center", va="center", fontsize=12, color="grey")

    out = os.path.join(SAVE_DIR, f"combined_panel_{fill_key}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   combined panel ({fill_key}) -> {out}")


# Main
def main():
    for config_key in ACTIVE_CONFIGS:
        set_active_config(config_key)
        _main_impl()


def _main_impl():
    global OUTPUT_DIR, SAVE_DIR, ABLATION_BASE
    OUTPUT_DIR    = _cfg.OUTPUT_DIR
    SAVE_DIR      = os.path.join(OUTPUT_DIR, "tissue_intensity")
    ABLATION_BASE = os.path.join(OUTPUT_DIR, "region_ablation")
    os.makedirs(SAVE_DIR, exist_ok=True)

    (_, _, _, df_all, full_ds, full_loader) = make_loaders()
    records = _collect(df_all, full_loader)

    if not records:
        print("No usable subjects found.")
        return

    ages_arr = np.array([r["age"] for r in records])
    bins     = _make_age_bins(ages_arr, n_bins=AGE_BIN_N)
    print("\nAge bins:")
    for label, lo, hi in bins:
        n = sum(1 for r in records if _assign_bin(r["age"], bins) == label)
        print(f"  {label}: {lo:.1f}-{hi:.1f}w  ({n} subjects)")

    # Plot 1: scatter (fill-independent)
    _plot_scatter(records)

    # Plot 2: one combined 3×4 panel per fill config
    for fill_key, fill_name in FILL_CONFIGS:
        _plot_combined_panel(records, bins, fill_key, fill_name)

    # CSV
    pd.DataFrame([{
        "corrected_age_weeks": r["age"],
        "gm_mean_01": r["gm_mean"],
        "wm_mean_01": r["wm_mean"],
        "gm_mean_raw": r["gm_mean_raw"],
        "wm_mean_raw": r["wm_mean_raw"],
    } for r in records]).to_csv(
        os.path.join(SAVE_DIR, "tissue_intensity_data.csv"),
        index=False, float_format="%.6f")

    print(f"\n All tissue-intensity outputs -> {SAVE_DIR}/")


if __name__ == "__main__":
    main()
