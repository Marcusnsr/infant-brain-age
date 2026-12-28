#!/usr/bin/env python3
"""
Generate the annotated HIM intensity-landmark histogram for the defence
(slide 35). Computed from a real BOBs reference scan + its BabySeg segmentation.

Landmarks (raw, pre-normalisation intensity space - where HIM operates):
    p1   = 1st percentile of foreground (non-zero) voxels
    uGM  = median grey-matter intensity   (labels 3, 42)
    uWM  = median white-matter intensity  (labels 2, 41)
    p99  = 99th percentile of foreground voxels

Run from code/ in the `thesis` conda env (needs nibabel + matplotlib + numpy).
"""
import os
import numpy as np
import nibabel as nib
import nibabel.processing as nibproc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
INPUT_SHAPE = (96, 96, 96)
GM_LIDS = [3, 42]    # L/R cortex
WM_LIDS = [2, 41]    # L/R white matter

# Representative mid-age-bin BOBs reference (corrected age ~26.7 wk)
T1_PATH  = os.path.join(BASE, "data_processed", "train", "BOBs_198202_5_T1w.nii.gz")
SEG_PATH = os.path.join(BASE, "datasets", "raw_segmentations", "BOBS_seg",
                        "sub-198202", "ses-005", "babyseg", "babyseg_out.nii.gz")
OUT_PATH = os.path.join(BASE, "latex", "images", "him_landmark_histogram.png")
REF_AGE  = 26.7


def center_crop_or_pad(vol, target_shape, fill=0):
    out = np.full(target_shape, fill, dtype=vol.dtype)
    src, dst = [], []
    for s_dim, t_dim in zip(vol.shape, target_shape):
        if s_dim >= t_dim:
            start = (s_dim - t_dim) // 2
            src.append(slice(start, start + t_dim)); dst.append(slice(0, t_dim))
        else:
            start = (t_dim - s_dim) // 2
            src.append(slice(0, s_dim)); dst.append(slice(start, start + s_dim))
    out[tuple(dst)] = vol[tuple(src)]
    return out


def main():
    assert os.path.exists(T1_PATH), f"missing T1: {T1_PATH}"
    assert os.path.exists(SEG_PATH), f"missing seg: {SEG_PATH}"

    t1_img = nib.load(T1_PATH)
    img = t1_img.get_fdata().astype(np.float32)
    img = center_crop_or_pad(img, INPUT_SHAPE, fill=0.0)

    seg_img = nib.load(SEG_PATH)
    seg_res = nibproc.resample_from_to(seg_img, t1_img, order=0, mode="constant", cval=0)
    seg = np.round(seg_res.get_fdata()).astype(np.int32)
    seg = center_crop_or_pad(seg, INPUT_SHAPE, fill=0)

    fg = img[img > 0]                       # foreground = non-zero (brain) voxels
    gm_mask = np.isin(seg, GM_LIDS)
    wm_mask = np.isin(seg, WM_LIDS)
    assert gm_mask.sum() > 10 and wm_mask.sum() > 10, "segmentation masks too small"

    p1   = float(np.percentile(fg, 1))
    p99  = float(np.percentile(fg, 99))
    uGM  = float(np.median(img[gm_mask]))
    uWM  = float(np.median(img[wm_mask]))
    print(f"landmarks: p1={p1:.1f}  uGM={uGM:.1f}  uWM={uWM:.1f}  p99={p99:.1f}")
    print(f"order p1<uGM<uWM<p99 ? {p1 < uGM < uWM < p99}")

    # ---- plot ----
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    ax.hist(fg, bins=120, range=(0, p99 * 1.08), color="#A9C4E0",
            alpha=0.85, edgecolor="none")

    lm = [("p1",  p1,  "#444444"),
          ("µGM", uGM, "#E07B39"),
          ("µWM", uWM, "#3B7DBF"),
          ("p99", p99, "#444444")]
    ymax = ax.get_ylim()[1]
    for name, val, col in lm:
        ax.axvline(val, color=col, lw=2.2, ls="--")
        ax.text(val, ymax * 0.97, f" {name}\n {val:.0f}", color=col,
                fontweight="bold", va="top", ha="left", fontsize=12)

    ax.set_xlabel("Voxel intensity (raw, pre-normalisation)")
    ax.set_ylabel("Voxel count")
    ax.set_title(f"HIM intensity landmarks\nBOBs reference scan (~{REF_AGE:.0f} wk)",
                 fontsize=14, fontweight="bold")
    ax.set_yticks([])
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=160)
    print("saved", OUT_PATH)


if __name__ == "__main__":
    main()
