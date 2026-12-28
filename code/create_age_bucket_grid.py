"""
Builds a 5-rows × 4-cols grid of coronal attribution maps:
  rows  = 5 methods (Vanilla, SmoothGrad, Grad-CAM, Occlusion, LIME)
  cols  = 4 age buckets (7-22 w, 22-29 w, 29-39 w, 39-52 w)

Source: individual per-bucket PNG files in age_buckets/bucket{N}_{range}/{method}_mean.png
Each source image is 3-plane (Sagittal | Coronal | Axial) + colorbar.
Coronal panel precise crop: x=734-1333, y=155-752 (measured from source images).

Output: latex/images/age_bucket_grid_all_methods.png
"""

import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR  = os.path.join(BASE_DIR, "interpretability_outputs", "zscore_norm", "age_buckets")
OUT_PATH = os.path.join(BASE_DIR, "latex", "images", "age_bucket_grid_all_methods.png")

METHODS = [
    ("vanilla",    "Vanilla Gradient"),
    ("smoothgrad", "SmoothGrad"),
    ("gradcam",    "Grad-CAM"),
    ("occlusion",  "Occlusion"),
    ("lime",       "LIME"),
]

BUCKETS = [
    ("bucket1_0w-25w",  "0-25 weeks"),
    ("bucket2_25w-33w", "25-33 weeks"),
    ("bucket3_33w-41w", "33-41 weeks"),
    ("bucket4_41w-52w", "41-52 weeks"),
]

# Precise coronal panel crop in each per-bucket source image
CX0, CX1 = 734, 1333
CY0, CY1 = 155, 752


def load_coronal(method_key: str, bucket_dir: str) -> np.ndarray:
    path = os.path.join(SRC_DIR, bucket_dir, f"{method_key}_mean.png")
    img  = Image.open(path).convert("RGB")
    crop = img.crop((CX0, CY0, CX1, CY1))
    return np.array(crop)


def main():
    n_rows = len(METHODS)
    n_cols = len(BUCKETS)

    cell     = 2.4   # inches - square cell so imshow fills it without letterboxing
    margin_l = 0.90  # inches - room for rotated row labels
    margin_r = 0.15
    margin_t = 0.65  # inches - room for suptitle + column titles
    margin_b = 0.08

    fig_w = n_cols * cell + margin_l + margin_r
    fig_h = n_rows * cell + margin_t + margin_b

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=150)
    gs  = gridspec.GridSpec(
        n_rows, n_cols,
        figure=fig,
        hspace=0.02,
        wspace=0.02,
        left=margin_l / fig_w,
        right=1 - margin_r / fig_w,
        top=1 - margin_t / fig_h,
        bottom=margin_b / fig_h,
    )

    for row_i, (method_key, method_name) in enumerate(METHODS):
        for col_i, (bucket_dir, lbl) in enumerate(BUCKETS):
            brain = load_coronal(method_key, bucket_dir)
            ax = fig.add_subplot(gs[row_i, col_i])
            ax.imshow(brain)
            ax.axis("off")

            if row_i == 0:
                ax.set_title(lbl, fontsize=11, fontweight="bold", pad=3)

            if col_i == 0:
                ax.text(
                    -0.06, 0.5, method_name,
                    transform=ax.transAxes,
                    ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    rotation=90,
                    clip_on=False,
                )

    fig.suptitle(
        "Age-Stratified Attribution Maps - All Methods (Coronal Plane)",
        fontsize=12, fontweight="bold",
    )

    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
