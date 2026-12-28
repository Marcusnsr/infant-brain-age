"""
Focused script that regenerates ONLY the age-bucket saliency panels and final
grid image using 4 quartile bins (standardised with all other age-bin plots in
the thesis).

Runs Steps 3 + 5 of the main interpretability pipeline only:
  Step 3 - Full-dataset attributions (all 134 subjects, 5 methods)
  Step 5 - Age-bucket analysis (4 quartile bins)

Skipped: per-subject maps (Step 1), faithfulness (Step 2), group-mean maps
(Step 4), gender comparison (Step 6), difference maps (Step 7), Dice summary
(Step 8).

Output:
  interpretability_outputs/zscore_norm/age_buckets/bucket{1-4}_*/{method}_mean.png
  latex/images/age_bucket_grid_all_methods.png

Estimated runtime: 1.5-2.5 hours on Apple M2 (MPS).

Run from code/ directory:
    conda activate thesis
    python regenerate_age_buckets_only.py
"""

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")

from tqdm import tqdm
import torch

# Ensure src/ is importable when run as a top-level script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.interpretability.config import (
    DEVICE, INPUT_SHAPE, N_AGE_BUCKETS,
    set_active_config,
)
import src.interpretability.config as _cfg
from src.interpretability.model import load_model
from src.interpretability.dataset import make_loaders
from src.interpretability.methods import (
    vanilla_gradient, smoothgrad, GradCAM3D,
    occlusion_sensitivity_3d, lime_3d,
    build_methods_dict,
)
from src.interpretability.visualization import plot_group_mean_on_mean_brain


# Step 3 - Full-dataset attributions
def collect_all_attributions(model, full_loader):
    """Run all 5 methods on every subject. Mirrors Step 3 in run_interpretability.py."""
    gradcam_hook   = GradCAM3D(model, model.conv4)
    all_vanilla    = []
    all_smoothgrad = []
    all_gradcam    = []
    all_occlusion  = []
    all_lime       = []
    all_images     = []
    all_ages       = []

    for img, age, sex, _ in tqdm(full_loader, desc="Step 3: computing attributions"):
        img = img.to(DEVICE)
        all_vanilla.append(vanilla_gradient(model, img))
        all_smoothgrad.append(smoothgrad(model, img))
        all_gradcam.append(gradcam_hook(img, target_size=INPUT_SHAPE))
        all_occlusion.append(occlusion_sensitivity_3d(model, img))
        all_lime.append(lime_3d(model, img))
        all_images.append(img.squeeze().cpu().numpy())
        all_ages.append(age.item())

    gradcam_hook.remove_hooks()
    return (all_vanilla, all_smoothgrad, all_gradcam, all_occlusion, all_lime,
            all_images, all_ages)


# Step 5 - Age-bucket analysis
def run_age_bucket_analysis(methods, brain_images, ages, output_dir, n_buckets):
    """
    Compute quartile age-bin boundaries, then save per-bucket mean attribution
    PNGs for each method.  Mirrors Step 5 in run_interpretability.py.
    """
    ages_arr    = np.array(ages)
    percentiles = np.linspace(0, 100, n_buckets + 1)
    boundaries  = np.percentile(ages_arr, percentiles)

    bucket_labels = []
    for i in range(n_buckets):
        lo    = boundaries[i]
        hi    = boundaries[i + 1]
        label = f"bucket{i+1}_{lo:.0f}w-{hi:.0f}w"
        bucket_labels.append((label, lo, hi))

    print(f"\n  Boundaries : {[f'{b:.2f}w' for b in boundaries]}")
    for lbl, lo, hi in bucket_labels:
        mask = (ages_arr >= lo) & (ages_arr <= hi if hi == ages_arr.max() else ages_arr < hi)
        print(f"  {lbl}  N={mask.sum()}")

    for label, lo, hi in bucket_labels:
        idx_bucket = (
            np.where((ages_arr >= lo) & (ages_arr <= hi))[0]
            if hi == ages_arr.max()
            else np.where((ages_arr >= lo) & (ages_arr < hi))[0]
        )
        if len(idx_bucket) == 0:
            print(f"  [WARNING] No subjects in bucket {label}")
            continue

        mean_brain = np.mean([brain_images[i] for i in idx_bucket], axis=0)
        bucket_dir = os.path.join(output_dir, "age_buckets", label)
        os.makedirs(bucket_dir, exist_ok=True)

        for key, (maps_list, cmap, title) in methods.items():
            mean_sal = np.mean([maps_list[i] for i in idx_bucket], axis=0)
            save_path = os.path.join(bucket_dir, f"{key}_mean.png")
            plot_group_mean_on_mean_brain(
                mean_brain, mean_sal,
                title=f"{title} - Age bucket: {lo:.0f}-{hi:.0f} w (N={len(idx_bucket)})",
                cmap=cmap,
                save_path=save_path,
            )
            print(f"  Saved: age_buckets/{label}/{key}_mean.png")

    return bucket_labels, boundaries


# Main
def main():
    # Only the zscore model is used for the thesis bucket grid
    set_active_config("zscore")
    output_dir = _cfg.OUTPUT_DIR

    os.makedirs(os.path.join(output_dir, "age_buckets"), exist_ok=True)

    print(f"\n  N_AGE_BUCKETS = {N_AGE_BUCKETS}  (should be 4)")
    print(f"  Output dir   = {output_dir}")

    print("\n" + "="*60)
    print("  Loading model and data ...")
    print("="*60)
    _, _, _, _, _, full_loader = make_loaders()
    brain_age_system, model    = load_model()

    print("\n" + "="*60)
    print("  STEP 3 - Full-dataset attributions (all subjects)")
    print("="*60)
    (all_vanilla, all_smoothgrad, all_gradcam, all_occlusion, all_lime,
     all_images, all_ages) = collect_all_attributions(model, full_loader)

    methods = build_methods_dict(
        all_vanilla, all_smoothgrad, all_gradcam, all_occlusion, all_lime
    )

    print("\n" + "="*60)
    print(f"  STEP 5 - Age-bucket analysis (N = {N_AGE_BUCKETS} quartile bins)")
    print("="*60)
    bucket_labels, boundaries = run_age_bucket_analysis(
        methods, all_images, all_ages, output_dir, N_AGE_BUCKETS
    )

    print("\n" + "="*60)
    print("  Assembling final grid image ...")
    print("="*60)
    import create_age_bucket_grid
    create_age_bucket_grid.main()

    print(f"\n{'='*60}")
    print(f"  Done!  Grid saved to:")
    print(f"  {create_age_bucket_grid.OUT_PATH}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
