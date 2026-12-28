"""
Brain-Region Interpretability via Occlusion Sensitivity + BabySeg Segmentations
- 3 occlude-value configurations.

For each test subject the occlusion patch (size 12, stride 8) is set to one of:
  fill_0    -> 0.0              (background / "black")
  fill_max  -> img.max()        (maximum signal in that subject's image / "white")
  fill_mean -> brain-voxel mean (mean of non-zero voxels - post-normalisation ~ 0)

All 3 occlusion maps are computed in a single pass over the dataset.
Each fill config produces:

  full_set/
    individual/   - per-subject occlusion + region overlays
    group/        - group-mean occlusion + region labels
    rankings/     - importance bars, scatter, threshold sweep
    connectivity/ - connected-component dominant-region bar chart
    statistics/   - CSVs

  age_bins/
    bin<n>_<lo>w-<hi>w/  - per-bin importance plots + stats
    cross_bin/            - heatmap, trajectories, rank comparison,
                            Spearman correlation, Kruskal-Wallis, CSVs

  cross_fill_comparison/  (top-level)
    top_regions_comparison.png
    comparison_summary.csv

Run from repo root:
    python -m src.interpretability.run_segmentation_attention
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
from scipy.ndimage import label as cc_label
from scipy.stats import spearmanr, mode as scipy_mode, kruskal, ttest_1samp
from tqdm import tqdm

import torch

warnings.filterwarnings("ignore")

from .config import (
    OUTPUT_DIR, DEVICE, INPUT_SHAPE,
    ACTIVE_CONFIGS, set_active_config,
    BRAIN_LABEL_IDS, REGION_LABELS, REGION_COLOURS, REGION_MARKERS,
    FILL_CONFIGS, AGE_BIN_N,
    THRESHOLD_PCTS, PRIMARY_THRESHOLD,
    OCCLUSION_PATCH, OCCLUSION_STRIDE,
)
import src.interpretability.config as _cfg
from .model              import load_model
from .dataset            import make_loaders
from .methods            import occlusion_sensitivity_3d
from .segmentation_utils import load_segmentation_in_model_space

SAVE_BASE = os.path.join(OUTPUT_DIR, "segmentation_attention")


# Directory helpers
def _makedirs(base, *parts):
    p = os.path.join(base, *parts)
    os.makedirs(p, exist_ok=True)
    return p


def _init_fill_dirs(fill_key: str) -> dict:
    base = os.path.join(SAVE_BASE, fill_key)
    dirs = {}
    for section in ("full_set",):
        for sub in ("individual", "group", "rankings", "connectivity", "statistics"):
            dirs[f"{section}/{sub}"] = _makedirs(base, section, sub)
    for sub in ("rankings", "statistics"):
        dirs[f"age_bins/{sub}"] = _makedirs(base, "age_bins", sub)
    dirs["cross_bin"] = _makedirs(base, "age_bins", "cross_bin")
    return dirs


# Fill-value helpers
def _make_fill_values(img_np: np.ndarray) -> dict:
    brain = img_np[img_np != 0]
    return {
        "fill_0":    0.0,
        "fill_max":  float(brain.max())  if brain.size > 0 else 0.0,
        "fill_mean": float(brain.mean()) if brain.size > 0 else 0.0,
    }


# Age-bin helpers  (shared logic with run_region_ablation)
def _make_age_bins(ages_arr: np.ndarray, n_bins: int = AGE_BIN_N):
    pcts = np.linspace(0, 100, n_bins + 1)
    boundaries = np.percentile(ages_arr, pcts)
    bins = []
    for i, (lo, hi) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        label = f"bin{i+1}_{lo:.0f}w-{hi:.0f}w"
        bins.append((label, lo, hi))
    return bins, boundaries


def _bin_subjects(ages_arr, bins):
    result = {}
    for i, (label, lo, hi) in enumerate(bins):
        if i == len(bins) - 1:
            idx = np.where((ages_arr >= lo) & (ages_arr <= hi))[0]
        else:
            idx = np.where((ages_arr >= lo) & (ages_arr < hi))[0]
        result[label] = idx
    return result


# Region-level stat helpers
def _get_top_k_mask(sal, brain_mask, pct=PRIMARY_THRESHOLD):
    brain_vals = sal[brain_mask > 0]
    if brain_vals.size == 0:
        return np.zeros_like(sal, dtype=bool)
    thresh = np.percentile(brain_vals, 100.0 - pct)
    return (sal >= thresh) & (brain_mask > 0)


def _cc_region_map(high_mask, seg):
    labeled, n_comps = cc_label(high_mask)
    rows = []
    for ci in range(1, n_comps + 1):
        mask_c = labeled == ci
        n_vox  = int(mask_c.sum())
        lbl_in = seg[mask_c]
        unique_lbl, counts = np.unique(lbl_in[lbl_in > 0], return_counts=True)
        if len(unique_lbl) == 0:
            dom_lbl, dom_name, dom_frac = 0, "Background", 0.0
        else:
            best    = np.argmax(counts)
            dom_lbl = int(unique_lbl[best])
            dom_name = REGION_LABELS.get(dom_lbl, f"Label_{dom_lbl}")
            dom_frac = float(counts[best]) / n_vox
        centroid = np.argwhere(mask_c).mean(axis=0)
        rows.append({"component": ci, "n_voxels": n_vox,
                     "dominant_label": dom_lbl, "dominant_name": dom_name,
                     "dominant_overlap_frac": dom_frac,
                     "centroid_d": centroid[0], "centroid_h": centroid[1],
                     "centroid_w": centroid[2]})
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def _region_stats(sal, seg, pct=PRIMARY_THRESHOLD):
    brain_mask = (seg > 0).astype(np.uint8)
    top_mask   = _get_top_k_mask(sal, brain_mask, pct=pct)
    n_top      = top_mask.sum()
    stats = {}
    for lid in BRAIN_LABEL_IDS:
        region_mask = seg == lid
        rv = int(region_mask.sum())
        if rv == 0:
            stats[lid] = dict(mean_sal=0.0, top_frac=0.0, region_vol=0)
            continue
        stats[lid] = dict(
            mean_sal   = float(sal[region_mask].mean()),
            top_frac   = float((top_mask & region_mask).sum()) / (n_top + 1e-8),
            region_vol = rv,
        )
    return stats


def _aggregate_region_stats(all_stats):
    """Average region stats across subjects -> DataFrame."""
    rows = []
    for lid in BRAIN_LABEL_IDS:
        vals = [s[lid] for s in all_stats if s[lid]["region_vol"] > 0]
        if not vals:
            continue
        rows.append({
            "label_id":      lid,
            "region_name":   REGION_LABELS.get(lid, f"Label_{lid}"),
            "mean_sal_mean": np.mean([v["mean_sal"]   for v in vals]),
            "mean_sal_std":  np.std( [v["mean_sal"]   for v in vals]),
            "top_frac_mean": np.mean([v["top_frac"]   for v in vals]),
            "top_frac_std":  np.std( [v["top_frac"]   for v in vals]),
            "vol_mean":      np.mean([v["region_vol"] for v in vals]),
            "n_subjects":    len(vals),
        })
    return pd.DataFrame(rows).sort_values("mean_sal_mean", ascending=False)


# Central-slice helper
def _central_slices(vol):
    D, H, W = vol.shape
    return vol[D//2, :, :], vol[:, H//2, :], vol[:, :, W//2]


# Data collection  (single pass - all 3 fill configs)
def collect_occlusion_data(model, brain_age_system, df_test, test_loader):
    """
    For each test subject, compute 3 occlusion maps (one per fill config)
    and collect per-region stats, component records, threshold-sweep data.

    Returns
    data_by_fill : dict  fill_key -> {
        "sals":     list of sal arrays (one per subject)
        "imgs":     list of img_np arrays
        "segs":     list of seg_96 arrays
        "ages":     list of float
        "reg_stats": list of per-subject region stats dicts
        "comp_recs": list of component DataFrames
        "thresh_recs": list of threshold-sweep dicts
        "subj_names": list of subject filenames
        "pred_vals": list of (true_age, pred_val) tuples
    }
    """
    fill_keys = [fk for fk, _ in FILL_CONFIGS]
    data_by_fill = {fk: {
        "sals": [], "imgs": [], "segs": [], "ages": [],
        "reg_stats": [], "comp_recs": [], "thresh_recs": [],
        "subj_names": [], "pred_vals": [],
    } for fk in fill_keys}

    seg_found = 0

    for (img, age, sex, path), row in tqdm(
            zip(test_loader, df_test.itertuples()),
            total=len(df_test), desc="Occlusion sensitivity (all fills)"):

        img     = img.to(DEVICE)
        img_np  = img.squeeze().cpu().numpy()
        age_val = age.item()
        fname   = os.path.basename(path[0])

        with torch.no_grad():
            pred_val = brain_age_system(img).item()

        df_row = df_test.loc[row.Index]
        seg_96 = load_segmentation_in_model_space(df_row, path[0])
        if seg_96 is None:
            print(f"  [WARN] No segmentation for {fname}")
            seg_96 = np.zeros(INPUT_SHAPE, dtype=np.int32)
        else:
            seg_found += 1

        brain_mask = (seg_96 > 0).astype(np.uint8)
        fill_vals  = _make_fill_values(img_np)

        for fk in fill_keys:
            fv = fill_vals[fk]
            sal = occlusion_sensitivity_3d(model, img,
                                           patch_size=OCCLUSION_PATCH,
                                           stride=OCCLUSION_STRIDE,
                                           occlude_value=fv)
            d = data_by_fill[fk]
            d["sals"].append(sal)
            d["imgs"].append(img_np)
            d["segs"].append(seg_96)
            d["ages"].append(age_val)
            d["subj_names"].append(fname)
            d["pred_vals"].append((age_val, pred_val))

            # Region stats
            d["reg_stats"].append(_region_stats(sal, seg_96, PRIMARY_THRESHOLD))

            # Connected components
            top_mask = _get_top_k_mask(sal, brain_mask, pct=PRIMARY_THRESHOLD)
            comp_df  = _cc_region_map(top_mask, seg_96)
            if not comp_df.empty:
                comp_df["subject"]  = fname
                comp_df["true_age"] = age_val
                comp_df["pred_age"] = pred_val
            d["comp_recs"].append(comp_df)

            # Threshold sweep
            tr = {"subject": fname, "true_age": age_val, "pred_age": pred_val}
            for pct in THRESHOLD_PCTS:
                top_m = _get_top_k_mask(sal, brain_mask, pct=pct)
                n_top = top_m.sum()
                for lid in BRAIN_LABEL_IDS:
                    tr[f"top{pct}pct_frac_lid{lid}"] = (
                        float((top_m & (seg_96 == lid)).sum()) / (n_top + 1e-8)
                    )
            d["thresh_recs"].append(tr)

    print(f"\nSegmentation found for {seg_found}/{len(df_test)} test subjects.")
    return data_by_fill


# Full-set plots
def _plot_individual(data, fill_name, dirs):
    """Save individual occlusion + region overlay PNGs."""
    for fname, (age_val, pred_val), sal, img_np, seg_96 in zip(
            data["subj_names"], data["pred_vals"],
            data["sals"], data["imgs"], data["segs"]):
        subj_info = f"True: {age_val:.1f}w  Pred: {pred_val:.1f}w  |  {fname}"
        brain_mask = (seg_96 > 0).astype(np.uint8)
        top_mask   = _get_top_k_mask(sal, brain_mask, pct=PRIMARY_THRESHOLD)

        planes_img = _central_slices(img_np)
        planes_seg = _central_slices(seg_96)
        planes_top = _central_slices(top_mask.astype(np.float32))
        plane_lbls = ["Sagittal", "Coronal", "Axial"]

        fig, axes = plt.subplots(1, 3, figsize=(17, 5))
        fig.suptitle(
            f"Occlusion Sensitivity · Top-{PRIMARY_THRESHOLD}% mapped to brain regions\n"
            f"{subj_info}  |  {fill_name}",
            fontsize=12, fontweight="bold",
        )
        for ax, img_sl, seg_sl, top_sl, lbl in zip(
                axes, planes_img, planes_seg, planes_top, plane_lbls):
            mn, mx = img_sl.min(), img_sl.max()
            img_n  = (img_sl - mn) / (mx - mn + 1e-8)
            rgba   = np.zeros((*img_sl.shape, 4), dtype=np.float32)
            for lid in BRAIN_LABEL_IDS:
                m2d = (seg_sl == lid)
                if m2d.any():
                    c = mcolors.to_rgba(REGION_COLOURS[lid])
                    rgba[m2d] = [c[0], c[1], c[2], 0.30]
            high_rgba = np.zeros((*img_sl.shape, 4), dtype=np.float32)
            high_rgba[top_sl > 0] = [1.0, 0.0, 0.0, 0.60]
            ax.imshow(np.rot90(img_n), cmap="gray", interpolation="nearest")
            ax.imshow(np.rot90(rgba),  interpolation="nearest")
            ax.imshow(np.rot90(high_rgba), interpolation="nearest")
            ax.set_title(lbl, fontsize=12)
            ax.axis("off")
        plt.tight_layout()
        save_name = f"occlusion_region_attn_{fname.replace('.nii.gz', '')}.png"
        plt.savefig(os.path.join(dirs["full_set/individual"], save_name),
                    dpi=130, bbox_inches="tight")
        plt.close(fig)


def _plot_region_bar(region_df, title, save_path,
                     metric="mean_sal_mean", xlabel="Mean Occlusion Sensitivity"):
    df_s  = region_df.sort_values(metric, ascending=True)
    names = df_s["region_name"].tolist()
    vals  = df_s[metric].tolist()
    cols  = [REGION_COLOURS.get(lid, "#888") for lid in df_s["label_id"].tolist()]
    fig, ax = plt.subplots(figsize=(10, max(6, len(names) * 0.42)))
    bars = ax.barh(names, vals, color=cols, edgecolor="k", linewidth=0.4)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.axvline(0, color="k", linewidth=0.6)
    for bar, val in zip(bars, vals):
        ax.text(val + max(vals) * 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_dual_ranking(region_df, fill_name, dirs):
    fig, axes = plt.subplots(1, 2, figsize=(18, max(8, len(region_df) * 0.42)))
    fig.suptitle(
        f"Brain Region Importance - Occlusion Sensitivity\n({fill_name})",
        fontsize=15, fontweight="bold")
    for ax, metric, xlabel, err_col in zip(
            axes,
            ["mean_sal_mean", "top_frac_mean"],
            ["Mean Occlusion Sensitivity Score",
             f"Fraction of Top-{PRIMARY_THRESHOLD}% Sensitivity Voxels"],
            ["mean_sal_std", "top_frac_std"]):
        df_s  = region_df.sort_values(metric, ascending=True)
        names = df_s["region_name"].tolist()
        vals  = df_s[metric].tolist()
        errs  = df_s[err_col].tolist()
        cols  = [REGION_COLOURS.get(l, "#888") for l in df_s["label_id"]]
        y_pos = range(len(names))
        ax.barh(y_pos, vals, xerr=errs, align="center",
                color=cols, edgecolor="k", linewidth=0.4,
                error_kw=dict(ecolor="black", capsize=3, linewidth=0.8))
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(names)
        ax.set_xlabel(xlabel)
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["full_set/rankings"], "region_importance_dual.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


def _plot_scatter_vol(region_df, fill_name, dirs):
    fig, ax = plt.subplots(figsize=(10, 7))
    x   = region_df["vol_mean"].values
    y   = region_df["top_frac_mean"].values
    nms = region_df["region_name"].values
    lids = region_df["label_id"].values
    for xi, yi, nm, lid_i in zip(x, y, nms, lids):
        ax.scatter([xi], [yi],
                   c=REGION_COLOURS.get(int(lid_i), "#888"),
                   marker=REGION_MARKERS.get(int(lid_i), "o"),
                   s=90, edgecolors="k", linewidths=0.5, zorder=3)
        ax.annotate(nm, (xi, yi), fontsize=8, ha="left", va="bottom",
                    textcoords="offset points", xytext=(3, 3))
    if len(x) > 2:
        r, p = spearmanr(x, y)
        ax.set_title(
            f"Occlusion Top-{PRIMARY_THRESHOLD}% Fraction vs Region Volume\n"
            f"Spearman r={r:.2f}, p={p:.3f}  |  {fill_name}",
            fontsize=13, fontweight="bold")
    ax.set_xlabel("Mean region volume (voxels)")
    ax.set_ylabel(f"Fraction of Top-{PRIMARY_THRESHOLD}% sensitivity voxels")
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["full_set/rankings"], "top_frac_vs_volume.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


def _plot_threshold_sweep(per_subj_df, fill_name, dirs):
    fig, axes = plt.subplots(
        1, len(THRESHOLD_PCTS),
        figsize=(6 * len(THRESHOLD_PCTS), max(8, len(BRAIN_LABEL_IDS) * 0.35)),
        sharey=True)
    fig.suptitle(
        f"Region Ranking Stability Across Thresholds\n({fill_name})",
        fontsize=14, fontweight="bold")
    for ax, pct in zip(axes, THRESHOLD_PCTS):
        frac_cols  = [c for c in per_subj_df.columns if f"top{pct}pct_frac_lid" in c]
        mean_fracs = {}
        for col in frac_cols:
            lid = int(col.split("lid")[-1])
            mean_fracs[lid] = per_subj_df[col].mean()
        sorted_items = sorted(mean_fracs.items(), key=lambda x: x[1], reverse=True)
        lids  = [it[0] for it in sorted_items]
        fracs = [it[1] for it in sorted_items]
        names = [REGION_LABELS.get(l, f"Label_{l}") for l in lids]
        cols_b = [REGION_COLOURS.get(l, "#888") for l in lids]
        ax.barh(names[::-1], fracs[::-1], color=cols_b[::-1], edgecolor="k", linewidth=0.4)
        ax.set_title(f"Top-{pct}%", fontsize=12)
        ax.set_xlabel("Mean fraction")
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["full_set/rankings"], "threshold_sweep_stability.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


def _plot_subject_region_heatmap(all_reg_stats, subj_names, fill_name, dirs):
    heat = np.zeros((len(BRAIN_LABEL_IDS), len(subj_names)), dtype=np.float32)
    for si, stats in enumerate(all_reg_stats):
        for ri, lid in enumerate(BRAIN_LABEL_IDS):
            heat[ri, si] = stats[lid]["top_frac"]

    region_names = [REGION_LABELS.get(l, f"Label_{l}") for l in BRAIN_LABEL_IDS]
    fig, ax = plt.subplots(figsize=(max(10, len(subj_names) * 0.6), 10))
    im = ax.imshow(heat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=heat.max())
    ax.set_yticks(range(len(region_names)))
    ax.set_yticklabels(region_names)
    ax.set_xticks(range(len(subj_names)))
    ax.set_xticklabels(subj_names, rotation=55, ha="right")
    ax.set_title(
        f"Fraction of Top-{PRIMARY_THRESHOLD}% Occlusion per Region × Subject\n"
        f"({fill_name})", fontsize=13, fontweight="bold")
    plt.colorbar(im, ax=ax, label=f"Fraction of top-{PRIMARY_THRESHOLD}%")
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["full_set/statistics"],
                             "subject_region_occlusion_heatmap.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


def _plot_connected_components(comp_recs, fill_name, dirs):
    if not comp_recs:
        return
    all_comp = pd.concat([c for c in comp_recs if not c.empty], ignore_index=True)
    if all_comp.empty:
        return
    comp_summary = (
        all_comp[all_comp["dominant_label"] > 0]
        .groupby("dominant_name")
        .agg(n_components=("component", "count"),
             total_voxels=("n_voxels", "sum"),
             mean_dom_frac=("dominant_overlap_frac", "mean"))
        .reset_index()
        .sort_values("total_voxels", ascending=False)
    )
    comp_top = comp_summary.head(15)
    cols_c = [REGION_COLOURS.get(
        next((l for l, n in REGION_LABELS.items() if n == rn), 0), "#888")
              for rn in comp_top["dominant_name"]]
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.bar(comp_top["dominant_name"], comp_top["total_voxels"],
           color=cols_c, edgecolor="k", linewidth=0.5)
    ax.set_xticklabels(comp_top["dominant_name"], rotation=40, ha="right")
    ax.set_ylabel("Total high-sensitivity voxels (all subjects)")
    ax.set_title(
        f"Connected Components -> Dominant Region\n"
        f"(Top-{PRIMARY_THRESHOLD}% occlusion | {fill_name})",
        fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["full_set/connectivity"],
                             "connected_components_by_region.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    comp_summary.to_csv(
        os.path.join(dirs["full_set/statistics"], "connected_component_summary.csv"),
        index=False, float_format="%.4f")


def _plot_group_mean(data, fill_name, dirs):
    """Group-mean occlusion map overlaid on mean brain + region labels."""
    mean_img = np.mean(data["imgs"], axis=0)
    mean_sal = np.mean(data["sals"], axis=0)

    seg_stack   = np.stack(data["segs"], axis=0)
    mode_result = scipy_mode(seg_stack, axis=0)
    mean_seg    = mode_result.mode.squeeze().astype(np.int32)

    brain_mask = (mean_seg > 0).astype(np.uint8)
    top_mask   = _get_top_k_mask(mean_sal, brain_mask, pct=PRIMARY_THRESHOLD)

    planes_img = _central_slices(mean_img)
    planes_seg = _central_slices(mean_seg)
    top_planes = [_central_slices(top_mask.astype(np.float32))[i] for i in range(3)]
    plane_lbls = ["Sagittal", "Coronal", "Axial"]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle(
        f"Group-Mean Occlusion Sensitivity + Brain Region Labels\n"
        f"(N={len(data['imgs'])}, Top-{PRIMARY_THRESHOLD}% | {fill_name})",
        fontsize=13, fontweight="bold")
    for ax, img_sl, seg_sl, top_sl, pl in zip(
            axes, planes_img, planes_seg, top_planes, plane_lbls):
        mn, mx = img_sl.min(), img_sl.max()
        img_n  = (img_sl - mn) / (mx - mn + 1e-8)
        rgba   = np.zeros((*img_sl.shape, 4), dtype=np.float32)
        for lid in BRAIN_LABEL_IDS:
            m2d = (seg_sl == lid)
            if m2d.any():
                c = mcolors.to_rgba(REGION_COLOURS[lid])
                rgba[m2d] = [c[0], c[1], c[2], 0.25]
        high_r = np.zeros((*img_sl.shape, 4), dtype=np.float32)
        high_r[top_sl > 0] = [1.0, 0.1, 0.1, 0.65]
        ax.imshow(np.rot90(img_n),  cmap="gray", interpolation="nearest")
        ax.imshow(np.rot90(rgba),   interpolation="nearest")
        ax.imshow(np.rot90(high_r), interpolation="nearest")
        ax.set_title(pl, fontsize=12)
        ax.axis("off")

    patches = [
        mpatches.Patch(color=REGION_COLOURS[l], label=REGION_LABELS[l])
        for l in BRAIN_LABEL_IDS if (mean_seg == l).any()
    ] + [mpatches.Patch(color="red",
                        label=f"Top-{PRIMARY_THRESHOLD}% occlusion sensitivity")]
    fig.legend(handles=patches, loc="lower center", ncol=5, fontsize=8,
               bbox_to_anchor=(0.5, -0.20), frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["full_set/group"],
                             "group_mean_occlusion_regions.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


# Age-bin analysis
def _run_age_bin_analysis(data, fill_key, fill_name, dirs, bins, bin_subjects_map):
    """Per-bin region importance + cross-bin comparisons."""
    ages_arr = np.array(data["ages"])
    all_reg_stats = data["reg_stats"]

    bin_summaries = {}

    for label, lo, hi in bins:
        idx = bin_subjects_map[label]
        if len(idx) == 0:
            continue
        bin_stats = [all_reg_stats[i] for i in idx]
        region_df = _aggregate_region_stats(bin_stats)
        if region_df.empty:
            continue
        bin_summaries[label] = region_df

        n_subj  = len(idx)
        bin_dir = _makedirs(os.path.join(SAVE_BASE, fill_key), "age_bins", label)

        rs_s = region_df.sort_values("mean_sal_mean", ascending=True)
        cols = [REGION_COLOURS.get(int(l), "#888") for l in rs_s["label_id"]]
        fig, ax = plt.subplots(figsize=(10, max(6, len(rs_s) * 0.42)))
        ax.barh(rs_s["region_name"], rs_s["mean_sal_mean"],
                xerr=rs_s["mean_sal_std"], color=cols, edgecolor="k", linewidth=0.4,
                error_kw=dict(ecolor="black", capsize=3, linewidth=0.8))
        ax.set_xlabel("Mean Occlusion Sensitivity Score")
        ax.set_title(
            f"Region Importance - {label.replace('_', ' ')}\n"
            f"(N={n_subj} | {fill_name})", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(bin_dir, "region_importance.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
        region_df.to_csv(os.path.join(bin_dir, "region_summary.csv"),
                         index=False, float_format="%.5f")

    if len(bin_summaries) < 2:
        return

    bin_labels = [b[0] for b in bins if b[0] in bin_summaries]
    all_regions = [REGION_LABELS.get(l, f"Label_{l}") for l in BRAIN_LABEL_IDS]

    # Importance matrix: regions × bins
    imp_matrix = np.full((len(BRAIN_LABEL_IDS), len(bin_labels)), np.nan)
    for bi, blbl in enumerate(bin_labels):
        rs  = bin_summaries[blbl]
        lut = dict(zip(rs["label_id"], rs["mean_sal_mean"]))
        for ri, lid in enumerate(BRAIN_LABEL_IDS):
            if lid in lut:
                imp_matrix[ri, bi] = lut[lid]

    #  Cross-bin importance heatmap
    fig, ax = plt.subplots(figsize=(max(9, len(bin_labels) * 2.5),
                                    max(8, len(BRAIN_LABEL_IDS) * 0.4)))
    im = ax.imshow(imp_matrix, cmap="YlOrRd", aspect="auto",
                   vmin=0, vmax=np.nanpercentile(imp_matrix, 95))
    ax.set_xticks(range(len(bin_labels)))
    ax.set_xticklabels([f"{lo:.0f}-{hi:.0f}w\n(N={len(bin_subjects_map[lbl])})"
                        for lbl, lo, hi in bins if lbl in bin_summaries],
                       fontsize=10)
    ax.set_yticks(range(len(all_regions)))
    ax.set_yticklabels(all_regions, fontsize=9)
    ax.set_title(f"Occlusion Importance Across Age Bins\n({fill_name})",
                 fontsize=13, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Mean Occlusion Sensitivity")
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["cross_bin"], "region_importance_heatmap.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

    #  Top-region trajectories
    # Pick top-8 by mean importance across all subjects
    global_mean = {lid: np.mean([s[lid]["mean_sal"]
                                 for s in all_reg_stats if s[lid]["region_vol"] > 0])
                   for lid in BRAIN_LABEL_IDS}
    top8_lids = sorted(global_mean, key=global_mean.get, reverse=True)[:8]

    fig, ax = plt.subplots(figsize=(11, 7))
    x_pos   = np.arange(len(bin_labels))
    for lid in top8_lids:
        ri = BRAIN_LABEL_IDS.index(lid) if lid in BRAIN_LABEL_IDS else None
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
    ax.set_ylabel("Mean Occlusion Sensitivity")
    ax.set_title(f"Top-8 Region Importance Trajectory Across Age Bins\n({fill_name})",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["cross_bin"], "top_region_trajectories.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

    #  Region rank comparison
    rank_matrix = np.zeros_like(imp_matrix, dtype=float)
    for bi in range(len(bin_labels)):
        col = imp_matrix[:, bi]
        vm  = ~np.isnan(col)
        if vm.sum() > 0:
            si  = np.argsort(col[vm])[::-1]
            fi  = np.where(vm)[0]
            for rp, ri in enumerate(fi[si]):
                rank_matrix[ri, bi] = rp + 1

    fig, ax = plt.subplots(figsize=(max(9, len(bin_labels) * 2.5),
                                    max(8, len(BRAIN_LABEL_IDS) * 0.4)))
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

    #  Spearman correlation: age vs occlusion importance
    spearman_rows = []
    for lid in BRAIN_LABEL_IDS:
        subject_ages = []
        subject_sals = []
        for age_val, stats in zip(data["ages"], data["reg_stats"]):
            if stats[lid]["region_vol"] > 0:
                subject_ages.append(age_val)
                subject_sals.append(stats[lid]["mean_sal"])
        if len(subject_ages) >= 3:
            r, p = spearmanr(subject_ages, subject_sals)
        else:
            r, p = np.nan, np.nan
        spearman_rows.append({"label_id": lid, "region_name": REGION_LABELS.get(lid, ""),
                               "spearman_r": r, "spearman_p": p})
    spearman_df = pd.DataFrame(spearman_rows).sort_values("spearman_r", key=abs,
                                                           ascending=False)

    valid_sp  = spearman_df.dropna(subset=["spearman_r"]).sort_values("spearman_r")
    colors_sp = ["#d73027" if r > 0 else "#4575b4" for r in valid_sp["spearman_r"]]
    fig, ax   = plt.subplots(figsize=(10, max(6, len(valid_sp) * 0.44)))
    ax.barh(valid_sp["region_name"], valid_sp["spearman_r"],
            color=colors_sp, edgecolor="k", linewidth=0.4)
    ax.axvline(0, color="k", linewidth=1.0)
    for i, (_, row_sp) in enumerate(valid_sp.iterrows()):
        if not np.isnan(row_sp["spearman_p"]) and row_sp["spearman_p"] < 0.05:
            ax.text(row_sp["spearman_r"] + 0.02 * np.sign(row_sp["spearman_r"]),
                    i, "*", va="center", fontsize=12, color="k")
    ax.set_xlabel("Spearman r  (age vs. occlusion importance)")
    ax.set_title(f"Age-Importance Correlation per Region\n({fill_name}; * p<0.05)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["cross_bin"], "spearman_age_correlation.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

    #  Kruskal-Wallis across bins
    kw_rows = []
    for lid in BRAIN_LABEL_IDS:
        groups = []
        for lbl, _, _ in bins:
            if lbl not in bin_summaries:
                continue
            idx = bin_subjects_map[lbl]
            g = [data["reg_stats"][i][lid]["mean_sal"]
                 for i in idx if data["reg_stats"][i][lid]["region_vol"] > 0]
            if len(g) >= 2:
                groups.append(np.array(g))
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

    cross_df = spearman_df.merge(kw_df, on=["label_id", "region_name"])
    cross_df["significant_age_trend"]  = (cross_df["spearman_p"].fillna(1) < 0.05).map({True: "Yes", False: "No"})
    cross_df["significant_age_effect"] = (cross_df["kw_p"].fillna(1) < 0.05).map({True: "Yes", False: "No"})
    cross_df.to_csv(os.path.join(dirs["cross_bin"], "cross_bin_statistics.csv"),
                    index=False, float_format="%.5f")

    sig = cross_df[cross_df["significant_age_trend"] == "Yes"]
    if not sig.empty:
        print(f"\n  Regions with significant age correlation (occlusion | {fill_name}):")
        for _, r in sig.iterrows():
            print(f"    {r['region_name']:<22}  r={r['spearman_r']:.3f}, "
                  f"p={r['spearman_p']:.4f}")


# Cross-fill comparison
def _cross_fill_comparison(all_region_dfs: dict):
    cfc_dir = _makedirs(SAVE_BASE, "cross_fill_comparison")
    fill_keys   = list(all_region_dfs.keys())
    fill_labels = [lab for _, lab in FILL_CONFIGS]

    ref_rs     = all_region_dfs[fill_keys[0]]
    top10_lids = ref_rs.head(10)["label_id"].tolist()
    top10_names = [REGION_LABELS.get(l, f"Label_{l}") for l in top10_lids]

    imp_data = {}
    for fk in fill_keys:
        rs  = all_region_dfs[fk]
        lut = dict(zip(rs["label_id"], rs["mean_sal_mean"]))
        imp_data[fk] = [lut.get(lid, np.nan) for lid in top10_lids]

    x      = np.arange(len(top10_lids))
    width  = 0.25
    cols_f = ["#4393c3", "#d6604d", "#74c476"]

    fig, ax = plt.subplots(figsize=(14, 7))
    for i, (fk, fl) in enumerate(zip(fill_keys, fill_labels)):
        ax.bar(x + (i - 1) * width, imp_data[fk], width,
               label=fl, color=cols_f[i], edgecolor="k", linewidth=0.4, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(top10_names, rotation=30, ha="right")
    ax.set_ylabel("Mean Occlusion Sensitivity Score")
    ax.set_title("Cross-Fill Comparison - Top-10 Regions (Occlusion Sensitivity)\n"
                 "(from Fill=0 ranking)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(cfc_dir, "top_regions_comparison.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

    rows = []
    for lid, rname in zip(top10_lids, top10_names):
        row = {"label_id": lid, "region_name": rname}
        for fk, fl in zip(fill_keys, fill_labels):
            rs  = all_region_dfs[fk]
            lut = dict(zip(rs["label_id"], rs["mean_sal_mean"]))
            row[fk + "_mean_sal"] = lut.get(lid, np.nan)
        rows.append(row)
    pd.DataFrame(rows).to_csv(
        os.path.join(cfc_dir, "comparison_summary.csv"),
        index=False, float_format="%.5f")
    print(f"\n  Cross-fill comparison saved to: {cfc_dir}/")


# Per-fill orchestration
def _analyse_fill(fill_key, fill_name, data, bins, bin_subjects_map):
    print(f"\n{'='*65}")
    print(f"  Analysing: {fill_name}")
    print(f"{'='*65}")

    dirs = _init_fill_dirs(fill_key)

    region_df   = _aggregate_region_stats(data["reg_stats"])
    per_subj_df = pd.DataFrame(data["thresh_recs"])

    # Save CSVs
    region_df.to_csv(
        os.path.join(dirs["full_set/statistics"], "region_occlusion_summary.csv"),
        index=False, float_format="%.5f")
    per_subj_df.to_csv(
        os.path.join(dirs["full_set/statistics"], "per_subject_threshold_sweep.csv"),
        index=False, float_format="%.5f")

    # Rankings
    _plot_region_bar(
        region_df,
        f"Brain Region Importance - Occlusion (mean score | {fill_name})",
        os.path.join(dirs["full_set/rankings"], "region_importance_occlusion_mean_sal.png"),
        metric="mean_sal_mean", xlabel="Mean Occlusion Sensitivity Score")
    _plot_region_bar(
        region_df.sort_values("top_frac_mean", ascending=True),
        f"Fraction of Top-{PRIMARY_THRESHOLD}% Sensitivity Voxels | {fill_name}",
        os.path.join(dirs["full_set/rankings"], "region_importance_occlusion_top_frac.png"),
        metric="top_frac_mean",
        xlabel=f"Fraction of Top-{PRIMARY_THRESHOLD}% Sensitivity Voxels")
    _plot_dual_ranking(region_df, fill_name, dirs)
    _plot_scatter_vol(region_df, fill_name, dirs)
    _plot_threshold_sweep(per_subj_df, fill_name, dirs)
    _plot_subject_region_heatmap(data["reg_stats"], data["subj_names"], fill_name, dirs)
    _plot_connected_components(data["comp_recs"], fill_name, dirs)
    _plot_group_mean(data, fill_name, dirs)
    _plot_individual(data, fill_name, dirs)

    # Age-bin analysis
    _run_age_bin_analysis(data, fill_key, fill_name, dirs, bins, bin_subjects_map)

    print(f"    {fill_name} complete -> {os.path.join(SAVE_BASE, fill_key)}/")
    return region_df


# Main
def main():
    for config_key in ACTIVE_CONFIGS:
        set_active_config(config_key)
        _main_impl()


def _main_impl():
    global OUTPUT_DIR, SAVE_BASE
    OUTPUT_DIR = _cfg.OUTPUT_DIR
    SAVE_BASE  = os.path.join(OUTPUT_DIR, "segmentation_attention")

    (df_test, test_ds, test_loader, *_) = make_loaders()
    brain_age_system, model = load_model()

    # Age bins (quartile-based)
    ages_arr = df_test["corrected_age_weeks"].values
    bins, _  = _make_age_bins(ages_arr)
    bin_subjects_map = _bin_subjects(ages_arr, bins)
    print("\nAge bins (quartile-based):")
    for lbl, lo, hi in bins:
        n = len(bin_subjects_map[lbl])
        print(f"  {lbl}:  {n} subjects  ({lo:.1f}-{hi:.1f}w)")

    # Single-pass occlusion collection
    print("\nComputing occlusion maps (3 fill configs, single data pass) ...")
    print("  Note: 3 × ~1300 forward passes per subject - this will take a while.")
    data_by_fill = collect_occlusion_data(model, brain_age_system, df_test, test_loader)

    # Analyse each fill config
    all_region_dfs = {}
    for fill_key, fill_name in FILL_CONFIGS:
        region_df = _analyse_fill(fill_key, fill_name,
                                  data_by_fill[fill_key], bins, bin_subjects_map)
        all_region_dfs[fill_key] = region_df

    # Cross-fill comparison
    print("\nBuilding cross-fill comparison ...")
    _cross_fill_comparison(all_region_dfs)

    print(f"\n  All segmentation-attention analyses complete.  Outputs -> {SAVE_BASE}")


if __name__ == "__main__":
    main()
