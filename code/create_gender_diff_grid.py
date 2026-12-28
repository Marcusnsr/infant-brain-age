"""
Builds a 5-rows × 3-cols grid of gender difference maps (Male − Female):
  rows  = 5 methods (Vanilla, SmoothGrad, Grad-CAM, Occlusion, LIME)
  cols  = 3 planes  (Sagittal, Coronal, Axial)

Source: interpretability_outputs/zscore_norm/gender/{method}_diff_male_minus_female.png
Each source image is 3-plane (Sagittal | Coronal | Axial) + colorbar.
Precise crop coords measured from source images (2329-2355 × 738 px):
  Sagittal: x=15-638,   y=101-722
  Coronal:  x=734-1357, y=101-722
  Axial:    x=1453-2076, y=101-722

Output: latex/images/gender_diff_all_methods.png
"""

import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR  = os.path.join(BASE_DIR, "interpretability_outputs", "zscore_norm", "gender")
OUT_PATH = os.path.join(BASE_DIR, "latex", "images", "gender_diff_all_methods.png")

METHODS = [
    ("vanilla",    "Vanilla Gradient"),
    ("smoothgrad", "SmoothGrad"),
    ("gradcam",    "Grad-CAM"),
    ("occlusion",  "Occlusion"),
    ("lime",       "LIME"),
]

PLANES = [
    (15,   638,  "Sagittal"),
    (734,  1357, "Coronal"),
    (1453, 2076, "Axial"),
]

PY0, PY1 = 101, 722   # row crop: excludes title and plane labels from source


def load_plane(method_key: str, x0: int, x1: int) -> np.ndarray:
    path = os.path.join(SRC_DIR, f"{method_key}_diff_male_minus_female.png")
    img  = Image.open(path).convert("RGB")
    crop = img.crop((x0, PY0, x1, PY1))
    return np.array(crop)


def main():
    n_rows = len(METHODS)
    n_cols = len(PLANES)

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
        for col_i, (x0, x1, plane_lbl) in enumerate(PLANES):
            brain = load_plane(method_key, x0, x1)
            ax = fig.add_subplot(gs[row_i, col_i])
            ax.imshow(brain)
            ax.axis("off")

            if row_i == 0:
                ax.set_title(plane_lbl, fontsize=11, fontweight="bold", pad=3)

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
        "Gender Attribution Difference Maps (Male − Female) - All Methods",
        fontsize=12, fontweight="bold",
    )

    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
