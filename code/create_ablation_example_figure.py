"""
Creates a figure showing a single test subject's brain MRI with the cortical
grey matter region ablated under three fill strategies (Fill=0, Fill=Mean,
Fill=Max), plus the original scan for comparison.

Displays the coronal mid-slice for each condition.
Output: latex/images/ablation_fill_example.png
"""

import os, sys
import numpy as np
import nibabel as nib
import nibabel.processing as nibproc
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

#  paths
BASE     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data_processed", "test")
SEG_ROOT = os.path.join(BASE, "datasets", "raw_segmentations", "BOBS_seg")
CSV_PATH = os.path.join(BASE, "labels.csv")
OUT_PATH = os.path.join(BASE, "latex", "images", "ablation_fill_example.png")

#  subject: BOBs 116845 session 3 (corr. age ~14.3 w)
SUBJECT_ID  = "116845"
SESSION_ID  = "3"
DATASET     = "BOBs"

# Cortex label IDs (L+R cortex)
CORTEX_IDS  = {3, 42}

INPUT_SHAPE = (96, 96, 96)


def center_crop_or_pad(arr, target_shape, fill=0):
    result = np.full(target_shape, fill, dtype=arr.dtype)
    src_slices, dst_slices = [], []
    for s, t in zip(arr.shape, target_shape):
        if s >= t:
            start = (s - t) // 2
            src_slices.append(slice(start, start + t))
            dst_slices.append(slice(0, t))
        else:
            pad_before = (t - s) // 2
            src_slices.append(slice(0, s))
            dst_slices.append(slice(pad_before, pad_before + s))
    result[tuple(dst_slices)] = arr[tuple(src_slices)]
    return result


def load_mri_and_seg():
    t1_fname = f"{DATASET}_{SUBJECT_ID}_{SESSION_ID}_T1w.nii.gz"
    t1_path  = os.path.join(DATA_DIR, t1_fname)
    if not os.path.exists(t1_path):
        raise FileNotFoundError(f"T1 not found: {t1_path}")

    # Load the preprocessed (resampled + padded) T1
    t1_img  = nib.load(t1_path)
    t1_data = t1_img.get_fdata().astype(np.float32)

    # Load raw segmentation and resample into the T1 voxel grid
    seg_path = os.path.join(
        SEG_ROOT, f"sub-{SUBJECT_ID}", f"ses-00{SESSION_ID}",
        "babyseg", "babyseg_out.nii.gz"
    )
    if not os.path.exists(seg_path):
        raise FileNotFoundError(f"Seg not found: {seg_path}")

    seg_img       = nib.load(seg_path)
    seg_resampled = nibproc.resample_from_to(
        seg_img, t1_img, order=0, mode="constant", cval=0
    )
    seg_np = np.round(seg_resampled.get_fdata()).astype(np.int32)
    seg_np = center_crop_or_pad(seg_np, INPUT_SHAPE, fill=0)

    # The T1 is already resampled/padded; we need to apply the final
    # centre-crop/pad to match the 96^3 model input shape
    t1_data = center_crop_or_pad(t1_data, INPUT_SHAPE, fill=0)

    # Intensity normalise (nonzero voxels only, to [0,1])
    nonzero = t1_data[t1_data > 0]
    if nonzero.size > 0:
        t1_data = np.clip((t1_data - nonzero.min()) / (nonzero.max() - nonzero.min() + 1e-8), 0, 1)

    return t1_data, seg_np


def apply_fill(t1, seg, cortex_ids, fill_value):
    result = t1.copy()
    cortex_mask = np.isin(seg, list(cortex_ids))
    result[cortex_mask] = fill_value
    return result


def main():
    t1, seg = load_mri_and_seg()

    brain_nonzero = t1[t1 > 0]
    fill_mean = float(brain_nonzero.mean())
    fill_max  = float(brain_nonzero.max())

    variants = [
        ("Original",   t1.copy()),
        ("Fill = 0",   apply_fill(t1, seg, CORTEX_IDS, 0.0)),
        ("Fill = Mean", apply_fill(t1, seg, CORTEX_IDS, fill_mean)),
        ("Fill = Max",  apply_fill(t1, seg, CORTEX_IDS, fill_max)),
    ]

    # Pick coronal mid-slice (axis 1 in RAS, near the centre)
    cortex_mask = np.isin(seg, list(CORTEX_IDS))
    # Find coronal slice with most cortex voxels
    cortex_counts = cortex_mask.sum(axis=(0, 2))
    best_slice = int(np.argmax(cortex_counts))

    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2), dpi=150)

    fig.suptitle(
        "Example subject - Corrected age ~14.3 weeks",
        fontsize=16, fontweight="bold"
    )

    vmin, vmax = 0.0, 1.0
    for ax, (title, volume) in zip(axes, variants):
        slc = volume[:, best_slice, :]
        slc = np.rot90(slc)
        ax.imshow(slc, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.axis("off")

    # Add a subtle red outline on the cortex mask for the original
    cortex_slc = cortex_mask[:, best_slice, :]
    cortex_slc = np.rot90(cortex_slc)
    axes[0].contour(cortex_slc, levels=[0.5], colors=["red"], linewidths=0.8)
    red_patch = mpatches.Patch(edgecolor="red", facecolor="none", label="Cortex region")
    axes[0].legend(handles=[red_patch], loc="lower left", fontsize=8,
                   framealpha=0.7, handlelength=1)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {OUT_PATH}")
    print(f"  fill_mean = {fill_mean:.4f}  fill_max = {fill_max:.4f}")
    print(f"  coronal slice = {best_slice}")


if __name__ == "__main__":
    main()
