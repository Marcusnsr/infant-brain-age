"""
Standardised plotting helpers shared by all analysis scripts.

All figures use the rcParams set in config.py, so font sizes / DPI are
consistent across the whole project.  Every function that produces a
figure accepts *save_path* (str | None) and *show* (bool).
"""

import itertools
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from .config import METHOD_CMAPS


# Low-level slice helpers
def get_plane_slices(volume: np.ndarray):
    """Return (sagittal, coronal, axial) central slices of a 3-D volume."""
    D, H, W = volume.shape
    return (
        volume[D // 2, :, :],   # sagittal
        volume[:, H // 2, :],   # coronal
        volume[:, :, W // 2],   # axial
    )


def _norm(arr: np.ndarray) -> np.ndarray:
    """Min-max normalise to [0, 1]."""
    mn, mx = arr.min(), arr.max()
    return (arr - mn) / (mx - mn + 1e-8)


# Saliency overlay  (3 planes)
def overlay_heatmap_3planes(
    img_vol:      np.ndarray,
    sal_vol:      np.ndarray,
    title:        str  = "",
    alpha:        float = 0.5,
    cmap:         str  = "hot",
    subject_info: str  = "",
    save_path:    Optional[str] = None,
    show:         bool = False,
):
    """
    Overlay *sal_vol* on *img_vol* in sagittal / coronal / axial planes.

    The title row shows the method name; subject_info (age, pred, sex) is
    rendered as a smaller subtitle so neither overlaps nor is tiny.
    """
    planes_img = get_plane_slices(img_vol)
    planes_sal = get_plane_slices(sal_vol)
    plane_lbls = ["Sagittal", "Coronal", "Axial"]
    sal_max    = sal_vol.max() if sal_vol.max() > 0 else 1.0

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.02)
    if subject_info:
        fig.text(0.5, 0.98, subject_info, ha="center", va="top", fontsize=11,
                 style="italic")

    for ax, img_sl, sal_sl, lbl in zip(axes, planes_img, planes_sal, plane_lbls):
        img_n = _norm(img_sl)
        sal_n = sal_sl / sal_max
        ax.imshow(np.rot90(img_n), cmap="gray", interpolation="nearest")
        ax.imshow(np.rot90(sal_n), cmap=cmap, alpha=alpha,
                  interpolation="nearest", vmin=0, vmax=1)
        ax.set_title(lbl, fontsize=12)
        ax.axis("off")

    # Shared colorbar
    cbar_ax = fig.add_axes([0.92, 0.12, 0.018, 0.72])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(vmin=0, vmax=sal_max))
    sm.set_array([])
    cb = plt.colorbar(sm, cax=cbar_ax, label="Attribution")
    cb.ax.tick_params(labelsize=10)
    cb.set_label("Attribution", size=11)

    plt.tight_layout(rect=[0, 0, 0.91, 0.97])
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_group_mean_on_mean_brain(
    mean_brain: np.ndarray,
    mean_sal:   np.ndarray,
    title:      str,
    cmap:       str = "hot",
    save_path:  Optional[str] = None,
    show:       bool = False,
):
    """Overlay group-mean saliency on group-mean brain (3-plane figure)."""
    overlay_heatmap_3planes(
        img_vol=mean_brain, sal_vol=mean_sal,
        title=title, alpha=0.5, cmap=cmap,
        save_path=save_path, show=show,
    )


# Signed difference map  (diverging palette)
def plot_difference_map(
    diff_vol:  np.ndarray,
    title:     str,
    save_path: Optional[str] = None,
    show:      bool = False,
):
    """Plot a signed difference attribution map with a diverging RdBu_r palette."""
    planes  = get_plane_slices(diff_vol)
    labels  = ["Sagittal", "Coronal", "Axial"]
    abs_max = max(np.abs(diff_vol).max(), 1e-8)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    for ax, sl, lbl in zip(axes, planes, labels):
        ax.imshow(np.rot90(sl), cmap="RdBu_r",
                  vmin=-abs_max, vmax=abs_max, interpolation="nearest")
        ax.set_title(lbl, fontsize=12)
        ax.axis("off")

    cbar_ax = fig.add_axes([0.92, 0.12, 0.018, 0.72])
    sm = plt.cm.ScalarMappable(cmap="RdBu_r",
                               norm=Normalize(vmin=-abs_max, vmax=abs_max))
    sm.set_array([])
    cb = plt.colorbar(sm, cax=cbar_ax, label="Δ Attribution")
    cb.ax.tick_params(labelsize=10)
    cb.set_label("Δ Attribution", size=11)

    plt.tight_layout(rect=[0, 0, 0.91, 1])
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


# Faithfulness evaluation plots
def plot_faithfulness_curves(
    pct_axis:    np.ndarray,
    del_mean:    dict,
    del_sem:     dict,
    ins_mean:    dict,
    ins_sem:     dict,
    del_auc:     dict,
    ins_auc:     dict,
    method_keys: list,
    method_names: dict,
    save_dir:    str,
):
    """
    Save three faithfulness figures:
      deletion_curves.png
      insertion_curves.png
      faithfulness_summary.png  (AUC bar chart)
    """
    colors = plt.cm.tab10(np.linspace(0, 1, len(method_keys)))

    #  Deletion curves
    fig, ax = plt.subplots(figsize=(10, 6))
    for m, c in zip(method_keys, colors):
        ax.plot(pct_axis, del_mean[m],
                label=f"{method_names[m]} (AUC={del_auc[m]:.3f})",
                color=c, linewidth=2.5)
        ax.fill_between(pct_axis,
                        del_mean[m] - del_sem[m],
                        del_mean[m] + del_sem[m],
                        alpha=0.15, color=c)
    ax.set_xlabel("% Voxels Deleted (most important first)")
    ax.set_ylabel("|Prediction change| (weeks)")
    ax.set_title("Deletion Curve\n(Higher = More Faithful)", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    fig.savefig(f"{save_dir}/deletion_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    #  Insertion curves
    fig, ax = plt.subplots(figsize=(10, 6))
    for m, c in zip(method_keys, colors):
        ax.plot(pct_axis, ins_mean[m],
                label=f"{method_names[m]} (AUC={ins_auc[m]:.3f})",
                color=c, linewidth=2.5)
        ax.fill_between(pct_axis,
                        ins_mean[m] - ins_sem[m],
                        ins_mean[m] + ins_sem[m],
                        alpha=0.15, color=c)
    ax.set_xlabel("% Voxels Revealed (most important first)")
    ax.set_ylabel("Prediction Similarity (1 − rel. error)")
    ax.set_title("Insertion Curve\n(Higher = More Faithful)", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    fig.savefig(f"{save_dir}/insertion_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    #  AUC summary bar chart
    names = [method_names[m] for m in method_keys]
    x     = np.arange(len(method_keys))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Faithfulness Evaluation - AUC Summary", fontweight="bold")

    d_vals = [del_auc[m] for m in method_keys]
    axes[0].bar(x, d_vals, width=0.6, color=colors)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20, ha="right")
    axes[0].set_ylabel("Deletion AUC (↑ = more faithful)")
    axes[0].set_title("Deletion AUC")
    for i, v in enumerate(d_vals):
        axes[0].text(i, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=10)

    i_vals = [ins_auc[m] for m in method_keys]
    axes[1].bar(x, i_vals, width=0.6, color=colors)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=20, ha="right")
    axes[1].set_ylabel("Insertion AUC (↑ = more faithful)")
    axes[1].set_title("Insertion AUC")
    for i, v in enumerate(i_vals):
        axes[1].text(i, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=10)

    plt.tight_layout()
    fig.savefig(f"{save_dir}/faithfulness_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# Sanity-check plots
def plot_cascading_results(
    mean_abs:    dict,
    mean_signed: dict,
    sem_abs:     dict,
    sem_signed:  dict,
    x_labels:    list,
    method_keys: list,
    method_names: dict,
    n_subjects:  int,
    save_dir:    str,
):
    """Save cascading_spearman_abs.png, _noabs.png, and _combined.png."""
    colors = plt.cm.tab10(np.linspace(0, 1, len(method_keys)))
    x_pos  = np.arange(len(x_labels))

    def _draw(ax, data, sems, ylim, ylabel):
        for m, c in zip(method_keys, colors):
            ax.plot(x_pos, data[m], marker="o", label=method_names[m],
                    color=c, linewidth=2.5)
            ax.fill_between(
                x_pos,
                np.array(data[m]) - np.array(sems[m]),
                np.array(data[m]) + np.array(sems[m]),
                alpha=0.15, color=c,
            )
        ax.axvline(x=0.5, color="black", linestyle="--", linewidth=1.2,
                   label="randomisation begins")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, rotation=28, ha="right")
        ax.set_xlabel("Layers randomised (top -> bottom)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.legend(loc="upper right")

    # Absolute
    fig, ax = plt.subplots(figsize=(11, 6))
    _draw(ax, mean_abs, sem_abs, (-0.1, 1.05), "Spearman rank correlation")
    ax.set_title(
        f"Cascading Randomization - Spearman Rank Correlation (|map|)\n"
        f"Brain Age 3-D CNN  |  N={n_subjects} test subjects",
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(f"{save_dir}/cascading_spearman_abs.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Signed
    fig, ax = plt.subplots(figsize=(11, 6))
    _draw(ax, mean_signed, sem_signed, (-1.05, 1.05), "Spearman rank correlation")
    ax.set_title(
        f"Cascading Randomization - Spearman Rank Correlation (Signed)\n"
        f"Brain Age 3-D CNN  |  N={n_subjects} test subjects",
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(f"{save_dir}/cascading_spearman_noabs.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Combined
    fig, axes = plt.subplots(2, 1, figsize=(11, 10), sharex=True)
    fig.suptitle(
        f"Cascading Randomization - Brain Age 3-D CNN\n"
        f"(N={n_subjects} test subjects, top->bottom layer randomisation)",
        fontweight="bold",
    )
    _draw(axes[0], mean_abs,    sem_abs,    (-0.1, 1.05), "Rank Corr (|map|)")
    _draw(axes[1], mean_signed, sem_signed, (-1.05, 1.05), "Rank Corr (signed)")
    axes[0].set_title("Spearman - Absolute Value", fontsize=13)
    axes[1].set_title("Spearman - Signed (No Abs)", fontsize=13)
    plt.tight_layout()
    fig.savefig(f"{save_dir}/cascading_combined.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_complete_randomization_bars(
    mean_abs_vals:    dict,
    mean_signed_vals: dict,
    std_abs_vals:     dict,
    std_signed_vals:  dict,
    method_keys:      list,
    method_names:     dict,
    save_dir:         str,
):
    """
    Save complete_random_bar_spearman_abs.png, _noabs.png, and _combined.png.
    """
    colors = plt.cm.tab10(np.linspace(0, 1, len(method_keys)))
    x      = np.arange(len(method_keys))
    names  = [method_names[m] for m in method_keys]

    def _bar_fig(vals, stds, ylabel, title_extra, fname, ylim):
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(x, vals, yerr=stds, capsize=6, color=colors, alpha=0.85,
                      error_kw=dict(elinewidth=1.5))
        ax.axhline(y=0, color="black", linewidth=1.0)
        ax.axhline(y=1, color="black", linewidth=1.0, linestyle="--", alpha=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=22, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(
            f"Complete Model Randomization - Spearman Rank Correlation "
            f"({title_extra})\n"
            "Trained vs. Fully randomised model\n"
            "Closer to 0 = sensitive to weights  |  Closer to 1 = invariant",
            fontweight="bold",
        )
        ax.set_ylim(*ylim)
        for bar, v, s in zip(bars, vals, stds):
            offset = s + 0.04 if v >= 0 else -(s + 0.12)
            ax.text(bar.get_x() + bar.get_width() / 2, v + offset,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=10)
        plt.tight_layout()
        fig.savefig(f"{save_dir}/{fname}", dpi=150, bbox_inches="tight")
        plt.close(fig)

    vals_a = [mean_abs_vals[m]    for m in method_keys]
    stds_a = [std_abs_vals[m]     for m in method_keys]
    vals_s = [mean_signed_vals[m] for m in method_keys]
    stds_s = [std_signed_vals[m]  for m in method_keys]

    _bar_fig(vals_a, stds_a, "Spearman Rank Corr (|map|)",
             "Absolute Value",  "complete_random_bar_spearman_abs.png",   (-0.2, 1.2))
    _bar_fig(vals_s, stds_s, "Spearman Rank Corr (signed)",
             "Signed / No Abs", "complete_random_bar_spearman_noabs.png", (-1.1, 1.25))

    # Combined
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(
        "Sanity Check - Complete Model Randomization\n"
        "Spearman Rank Correlation: Trained vs. Fully Randomised Model",
        fontweight="bold",
    )
    for ax_, vals, stds, metric, ylim in [
        (axes[0], vals_a, stds_a, "Absolute Value", (-0.2, 1.2)),
        (axes[1], vals_s, stds_s, "Signed / No Abs", (-1.1, 1.25)),
    ]:
        brs = ax_.bar(x, vals, yerr=stds, capsize=6, color=colors, alpha=0.85,
                      error_kw=dict(elinewidth=1.5))
        ax_.axhline(y=0, color="black", linewidth=0.8)
        ax_.set_xticks(x)
        ax_.set_xticklabels(names, rotation=22, ha="right")
        ax_.set_ylabel("Spearman Rank Correlation")
        ax_.set_title(f"Spearman ({metric})", fontsize=13)
        ax_.set_ylim(*ylim)
        for br, v in zip(brs, vals):
            y_txt = v + 0.05 if v >= 0 else v - 0.12
            ax_.text(br.get_x() + br.get_width() / 2, y_txt,
                     f"{v:.3f}", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    fig.savefig(f"{save_dir}/complete_random_bar_combined.png",
                dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sanity_summary(df, save_dir: str):
    """
    Summary pass/fail bar chart (green ≤ 0.5, red > 0.5).
    Saved as sanity_check_summary.png.
    """
    methods     = df["method"].tolist()
    abs_vals    = df["complete_rand_spearman_abs_mean"].tolist()
    signed_vals = df["complete_rand_spearman_signed_mean"].tolist()
    stds_a      = df["complete_rand_spearman_abs_std"].tolist()
    stds_s      = df["complete_rand_spearman_signed_std"].tolist()
    bar_colors  = ["#2ca02c" if v < 0.5 else "#d62728" for v in abs_vals]
    x           = np.arange(len(methods))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "Sanity Check Results - Brain Age 3-D CNN\n"
        "Model Parameter Randomization Test (Complete Randomization)\n"
        "Green = passes (≤ 0.5)  |  Red = fails (> 0.5)",
        fontweight="bold",
    )

    for ax_, vals, stds, title in [
        (axes[0], abs_vals,    stds_a, "Spearman Rank Corr (Absolute Value)"),
        (axes[1], signed_vals, stds_s, "Spearman Rank Corr (Signed / No Abs)"),
    ]:
        bars = ax_.bar(x, vals, yerr=stds, capsize=6, color=bar_colors, alpha=0.85,
                       error_kw=dict(elinewidth=1.5))
        ax_.axhline(y=0.5, color="grey", linestyle=":", linewidth=2,
                    label="threshold = 0.5")
        ax_.axhline(y=0,   color="black", linewidth=0.8)
        ax_.set_xticks(x)
        ax_.set_xticklabels(methods, rotation=22, ha="right")
        ax_.set_ylabel("Spearman Rank Correlation")
        ax_.set_title(title, fontsize=13)
        ax_.set_ylim(-0.25, 1.2)
        ax_.legend()
        for bar, v in zip(bars, vals):
            ax_.text(bar.get_x() + bar.get_width() / 2,
                     max(v, 0) + 0.05,
                     f"{v:.3f}", ha="center", fontsize=10)

    plt.tight_layout()
    fig.savefig(f"{save_dir}/sanity_check_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_visual_comparison(
    img_np:       np.ndarray,
    trained_maps: dict,
    random_maps:  dict,
    method_keys:  list,
    method_names: dict,
    method_cmaps: dict,
    save_dir:     str,
):
    """
    Grid: rows = methods, columns = [Trained, Randomised].
    Each cell shows the central sagittal slice with attribution overlay.
    Saved as saliency_map_grid_trained_vs_random.png.
    """
    n_methods = len(method_keys)
    D = img_np.shape[0]
    ax_img = img_np[D // 2, :, :]
    img_n  = _norm(ax_img)

    fig, axes = plt.subplots(n_methods, 2, figsize=(12, 4.5 * n_methods))
    fig.suptitle(
        "Saliency Maps: Trained Model  vs.  Fully Randomised Model\n"
        "(Central sagittal slice, absolute-value attribution)",
        fontweight="bold",
    )

    axes[0, 0].set_title("Trained Model",     fontsize=13, fontweight="bold")
    axes[0, 1].set_title("Randomised Model",  fontsize=13, fontweight="bold")

    for row, m in enumerate(method_keys):
        for col, maps_dict in enumerate([trained_maps, random_maps]):
            ax    = axes[row, col]
            sal   = maps_dict[m]
            sal_s = sal[D // 2, :, :]
            sal_n = _norm(sal_s)
            ax.imshow(np.rot90(img_n), cmap="gray", interpolation="nearest")
            ax.imshow(np.rot90(sal_n), cmap=method_cmaps[m],
                      alpha=0.55, interpolation="nearest", vmin=0, vmax=1)
            if col == 0:
                ax.set_ylabel(method_names[m], fontsize=11, fontweight="bold")
            ax.axis("off")

    plt.tight_layout(rect=[0, 0, 0.93, 1])

    for row, m in enumerate(method_keys):
        pos = axes[row, 1].get_position()
        cbar_ax = fig.add_axes([0.94, pos.y0 + pos.height * 0.15,
                                0.013, pos.height * 0.7])
        sm = plt.cm.ScalarMappable(
            cmap=method_cmaps[m], norm=Normalize(vmin=0, vmax=1)
        )
        sm.set_array([])
        cb = plt.colorbar(sm, cax=cbar_ax, label="Attribution")
        cb.ax.tick_params(labelsize=9)
        cb.set_label("Attribution", size=10)

    fig.savefig(
        f"{save_dir}/saliency_map_grid_trained_vs_random.png",
        dpi=150, bbox_inches="tight",
    )
    plt.close(fig)


# Age-bucket summary figure
def plot_age_bucket_summary(
    method_key:    str,
    method_title:  str,
    cmap:          str,
    valid_buckets: list,          # [(label, lo, hi), ...]
    bucket_means:  dict,          # {label: mean_sal_array}
    ages_arr:      np.ndarray,
    brain_images:  list,
    save_path:     str,
):
    """
    Summary figure with 3 rows (planes) x N_buckets columns.
    Shared colour scale across buckets.
    """
    plane_names = ["Sagittal", "Coronal", "Axial"]
    n_buckets   = len(valid_buckets)
    if n_buckets == 0:
        return

    sal_global_max = max(
        (bucket_means[lbl].max() for lbl, _, _ in valid_buckets
         if lbl in bucket_means),
        default=1.0,
    ) or 1.0

    fig, axes = plt.subplots(3, n_buckets,
                             figsize=(6 * n_buckets + 1, 15))
    if n_buckets == 1:
        axes = axes[:, np.newaxis]

    fig.suptitle(f"{method_title} - Age Bucket Comparison",
                 fontsize=16, fontweight="bold")

    for col_i, (lbl, lo, hi) in enumerate(valid_buckets):
        idx_b = (np.where((ages_arr >= lo) & (ages_arr <= hi))[0]
                 if hi == ages_arr.max()
                 else np.where((ages_arr >= lo) & (ages_arr < hi))[0])

        mean_brain = np.mean([brain_images[i] for i in idx_b], axis=0)
        mean_sal   = bucket_means[lbl]
        sal_max    = mean_sal.max() if mean_sal.max() > 0 else 1.0

        for row_i, (b_sl, s_sl, pname) in enumerate(
                zip(
                    get_plane_slices(mean_brain),
                    get_plane_slices(mean_sal),
                    plane_names,
                )):
            ax  = axes[row_i, col_i]
            b_n = _norm(b_sl)
            ax.imshow(np.rot90(b_n), cmap="gray")
            ax.imshow(np.rot90(s_sl / sal_max), cmap=cmap,
                      alpha=0.5, vmin=0, vmax=1)
            if row_i == 0:
                ax.set_title(
                    f"{lo:.0f}-{hi:.0f} w\n(N={len(idx_b)})",
                    fontsize=12,
                )
            if col_i == 0:
                ax.text(
                    -0.07, 0.5, pname,
                    transform=ax.transAxes,
                    fontsize=12, fontweight="bold",
                    va="center", ha="right", rotation=90,
                )
            ax.axis("off")

    plt.tight_layout(rect=[0, 0, 0.92, 1])
    cbar_ax = fig.add_axes([0.93, 0.12, 0.015, 0.72])
    sm = plt.cm.ScalarMappable(cmap=cmap,
                               norm=Normalize(vmin=0, vmax=sal_global_max))
    sm.set_array([])
    cb = plt.colorbar(sm, cax=cbar_ax, label="Attribution")
    cb.ax.tick_params(labelsize=10)
    cb.set_label("Attribution", size=11)

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# Pairwise Dice overlap heatmap
def plot_dice_heatmap(
    dice_matrix:   np.ndarray,
    display_names: list,
    save_path:     str,
):
    """Pairwise Dice overlap heatmap for group-mean saliency maps."""
    try:
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(
            dice_matrix, annot=True, fmt=".3f",
            xticklabels=display_names, yticklabels=display_names,
            cmap="Blues", vmin=0, vmax=1, ax=ax,
            annot_kws={"size": 11},
        )
        ax.tick_params(labelsize=11)
    except ImportError:
        fig, ax = plt.subplots(figsize=(9, 7))
        n = len(display_names)
        im = ax.imshow(dice_matrix, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(n))
        ax.set_xticklabels(display_names, rotation=40, ha="right")
        ax.set_yticks(range(n))
        ax.set_yticklabels(display_names)
        for i, j in itertools.product(range(n), range(n)):
            ax.text(j, i, f"{dice_matrix[i, j]:.3f}",
                    ha="center", va="center", fontsize=11)
        plt.colorbar(im, ax=ax)

    ax.set_title("Pairwise Dice Overlap - Top-10% Saliency Voxels (Group Mean)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
