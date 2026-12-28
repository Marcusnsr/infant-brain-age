"""
Regenerates three plots in latex/images/ that still showed old age bins:

  1. vanilla_age_bucket_summary.png   (3-bin -> 4-bin summary)
  2. gradcam_age_bucket_summary.png   (3-bin -> 4-bin summary)
  3. gradcam_age_diff.png             (3-bin coronal diffs -> 4-bin coronal evolution)
  4. top_region_trajectories.png      (copy from region_ablation source which already uses 4 bins)

All done WITHOUT re-running model inference - uses already-saved per-bucket mean PNGs.

Per-bucket source PNGs at:
  interpretability_outputs/zscore_norm/age_buckets/bucket{i}_{range}/{method}_mean.png
Each source image: 2286×768 px, 3-panel layout (Sagittal | Coronal | Axial | colorbar).

Panel pixel coordinates (derived from create_age_bucket_grid.py coronal crop):
  Sagittal : x=135-734,  y=155-752
  Coronal  : x=734-1333, y=155-752
  Axial    : x=1333-1932, y=155-752

Run from code/ directory:
    python regenerate_stale_age_bin_plots.py
"""

import os
import shutil
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
BUCKET_DIR = os.path.join(BASE_DIR, "interpretability_outputs", "zscore_norm", "age_buckets")
OUT_DIR    = os.path.join(BASE_DIR, "latex", "images")

# Confirmed 4-bin structure from the already-run regeneration
BUCKETS = [
    ("bucket1_0w-25w",  "0-25 w"),
    ("bucket2_25w-33w", "25-33 w"),
    ("bucket3_33w-41w", "33-41 w"),
    ("bucket4_41w-52w", "41-52 w"),
]

# Exact panel pixel coordinates verified across all bucket/method PNGs (2286×768).
# CY0=160 skips the subtitle text rendered at the top of each source PNG.
CROPS = {
    "Sagittal": (15,   160, 613,  752),   # (x0, y0, x1, y1)
    "Coronal":  (734,  160, 1399, 752),
    "Axial":    (1402, 160, 2051, 752),
}

PLANE_ORDER = ["Sagittal", "Coronal", "Axial"]


def load_plane(method: str, bucket_dir: str, plane: str) -> np.ndarray:
    """
    Load a plane crop from a bucket mean PNG and tight-crop to actual brain
    content by removing pure-white margins (R=G=B=255).
    """
    path = os.path.join(BUCKET_DIR, bucket_dir, f"{method}_mean.png")
    img  = Image.open(path).convert("RGB")
    x0, y0, x1, y1 = CROPS[plane]
    crop = img.crop((x0, y0, x1, y1))

    # Auto-trim rows/cols that are all pure white (value > 250 in all channels)
    arr   = np.array(crop)
    white = (arr > 250).all(axis=2)      # True where pixel is near-white

    rows_with_content = np.where(~white.all(axis=1))[0]   # rows that have ≥1 non-white px
    cols_with_content = np.where(~white.all(axis=0))[0]   # cols that have ≥1 non-white px

    if rows_with_content.size and cols_with_content.size:
        r0, r1 = rows_with_content[0],  rows_with_content[-1]  + 1
        c0, c1 = cols_with_content[0],  cols_with_content[-1]  + 1
        arr = arr[r0:r1, c0:c1]

    return arr


# 1 + 2: *_age_bucket_summary.png  (3 planes × 4 buckets grid)
#   Uses PIL direct composition so every panel is exactly the same pixel size
#   - guarantees perfect row/column alignment regardless of crop aspect ratio.
CELL_W     = 430    # each panel cell width  (px)
CELL_H     = 430    # each panel cell height (px)
GAP        = 8      # gap between cells (px)
LEFT_PAD   = 90     # left margin for row labels
TOP_PAD    = 80     # top margin for column labels + title
BOTTOM_PAD = 20
RIGHT_PAD  = 20

def _try_font(size: int, bold: bool = False):
    """Return a PIL font - prefers DejaVu Sans (always present on this system)."""
    candidates = [
        "/Library/Fonts/DejaVuSans-Bold.ttf" if bold else "/Library/Fonts/DejaVuSans.ttf",
        "/Library/Fonts/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def make_summary(method: str, title: str, out_filename: str):
    n_rows = len(PLANE_ORDER)   # 3
    n_cols = len(BUCKETS)       # 4

    canvas_w = LEFT_PAD + n_cols * CELL_W + (n_cols - 1) * GAP + RIGHT_PAD
    canvas_h = TOP_PAD  + n_rows * CELL_H + (n_rows - 1) * GAP + BOTTOM_PAD

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(255, 255, 255))
    draw   = ImageDraw.Draw(canvas)

    font_title  = _try_font(22, bold=True)
    font_col    = _try_font(20, bold=True)
    font_row    = _try_font(18, bold=True)

    #  Title
    title_text = f"{title} - Age Bucket Comparison (4 Quartile Bins)"
    bbox = draw.textbbox((0, 0), title_text, font=font_title)
    tw = bbox[2] - bbox[0]
    draw.text(((canvas_w - tw) // 2, 8), title_text,
              fill=(0, 0, 0), font=font_title)

    #  Column headers
    for col_i, (_, lbl) in enumerate(BUCKETS):
        cx = LEFT_PAD + col_i * (CELL_W + GAP) + CELL_W // 2
        bbox = draw.textbbox((0, 0), lbl, font=font_col)
        tw = bbox[2] - bbox[0]
        draw.text((cx - tw // 2, 40), lbl, fill=(0, 0, 0), font=font_col)

    #  Panels + row labels
    for row_i, plane in enumerate(PLANE_ORDER):
        for col_i, (bucket_dir, _) in enumerate(BUCKETS):
            # Load and resize to exactly CELL_W × CELL_H
            raw   = load_plane(method, bucket_dir, plane)
            panel = Image.fromarray(raw).resize(
                (CELL_W, CELL_H), Image.LANCZOS)

            x = LEFT_PAD + col_i * (CELL_W + GAP)
            y = TOP_PAD  + row_i * (CELL_H + GAP)
            canvas.paste(panel, (x, y))

        # Row label - centred vertically on the row, rotated 90°
        cy = TOP_PAD + row_i * (CELL_H + GAP) + CELL_H // 2
        bbox = draw.textbbox((0, 0), plane, font=font_row)
        th = bbox[3] - bbox[1]
        tw = bbox[2] - bbox[0]

        # Draw label into a small temporary image, rotate, paste
        lbl_img = Image.new("RGB", (tw + 4, th + 4), (255, 255, 255))
        lbl_draw = ImageDraw.Draw(lbl_img)
        lbl_draw.text((2, 2), plane, fill=(0, 0, 0), font=font_row)
        lbl_rot = lbl_img.rotate(90, expand=True)
        paste_x = (LEFT_PAD - lbl_rot.width) // 2
        paste_y = cy - lbl_rot.height // 2
        canvas.paste(lbl_rot, (paste_x, paste_y))

    #  Save
    for dest_dir in [BUCKET_DIR, OUT_DIR]:
        out_path = os.path.join(dest_dir, out_filename)
        canvas.save(out_path, dpi=(150, 150))
        print(f"  Saved: {out_path}")


# 3: gradcam_age_diff.png  - coronal evolution across 4 age bins
#    (old file showed pairwise diffs of 3 bins; replaced by 4-bin evolution)
def make_gradcam_age_diff():
    method = "gradcam"
    plane  = "Coronal"

    fig, axes = plt.subplots(1, 4, figsize=(16, 4), dpi=150)
    fig.suptitle(
        "GradCAM Age Evolution - Coronal Plane (4 Quartile Bins)",
        fontsize=13, fontweight="bold",
    )

    for ax, (bucket_dir, lbl) in zip(axes, BUCKETS):
        panel = load_plane(method, bucket_dir, plane)
        ax.imshow(panel)
        ax.set_title(lbl, fontsize=12, fontweight="bold")
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = os.path.join(OUT_DIR, "gradcam_age_diff.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# 4: top_region_trajectories.png  - copy from region_ablation source (already 4 bins)
def copy_top_region_trajectories():
    src = os.path.join(
        BASE_DIR, "interpretability_outputs", "zscore_norm",
        "region_ablation", "fill_0", "age_bins", "cross_bin",
        "top_region_trajectories.png",
    )
    dst = os.path.join(OUT_DIR, "top_region_trajectories.png")
    shutil.copy2(src, dst)
    print(f"  Copied: {src}")
    print(f"       -> {dst}")


# Main
def main():
    print("\n=== Regenerating stale age-bin plots ===\n")

    print("1/4  vanilla_age_bucket_summary.png")
    make_summary("vanilla",   "Vanilla Gradient", "vanilla_age_bucket_summary.png")

    print("\n2/4  gradcam_age_bucket_summary.png")
    make_summary("gradcam",   "Grad-CAM",          "gradcam_age_bucket_summary.png")

    print("\n3/4  gradcam_age_diff.png")
    make_gradcam_age_diff()

    print("\n4/4  top_region_trajectories.png")
    copy_top_region_trajectories()

    print("\n=== All done. ===\n")


if __name__ == "__main__":
    main()
