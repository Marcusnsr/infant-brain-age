"""
Compact script that re-computes age-bucket mean attribution maps using the
FIXED bins [0-25, 25-33, 33-41, 41-52] weeks (aligned with the NIBS-CP / HIM
analysis) instead of data-derived quartiles.

This avoids re-running the full ~2-4 hour interpretability pipeline:
it skips all per-subject individual PNGs and faithfulness evaluation,
and only computes/saves the bucket mean maps needed by create_age_bucket_grid.py.

Run from code/ directory:
    conda activate thesis
    python rebucket_training_attribution.py

Output:
    interpretability_outputs/zscore_norm/age_buckets/
        bucket1_0w-25w/{method}_mean.png  (x5 methods)
        bucket2_25w-33w/{method}_mean.png
        bucket3_33w-41w/{method}_mean.png
        bucket4_41w-52w/{method}_mean.png
    latex/images/age_bucket_grid_all_methods.png   (final thesis figure)
"""

import os
import subprocess
import numpy as np
import torch
import warnings
warnings.filterwarnings("ignore")

from tqdm import tqdm

#  Use the same config / modules as the full pipeline
import src.interpretability.config as _cfg
from src.interpretability.config import (
    OUTPUT_DIR, DEVICE, INPUT_SHAPE,
    METHOD_KEYS, METHOD_NAMES, METHOD_CMAPS,
    ACTIVE_CONFIGS, set_active_config,
)
from src.interpretability.model   import load_model
from src.interpretability.dataset import make_loaders
from src.interpretability.methods import (
    vanilla_gradient, smoothgrad, GradCAM3D,
    occlusion_sensitivity_3d, lime_3d,
    build_methods_dict,
)
from src.interpretability.visualization import plot_group_mean_on_mean_brain

#  Fixed bin boundaries
FIXED_BOUNDARIES = np.array([0.0, 25.0, 33.0, 41.0, 52.0])


def run_rebucket(config_name: str = "zscore"):
    set_active_config(config_name)
    output_dir = _cfg.OUTPUT_DIR
    bucket_base = os.path.join(output_dir, "age_buckets")
    os.makedirs(bucket_base, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Config: {config_name}  |  Output: {output_dir}")
    print(f"{'='*60}\n")

    #  Load model and data
    print("Loading model and data...")
    from src.interpretability.config import N_SUBJECTS
    (_, _, _, df_all, full_ds, full_loader) = make_loaders(n_subjects=N_SUBJECTS)
    brain_age_system, model = load_model()

    #  Collect all attributions (no individual PNGs saved)
    print(f"\nComputing attributions for {len(full_ds)} subjects × 5 methods...")
    gradcam_hook   = GradCAM3D(model, model.conv4)
    all_vanilla    = []
    all_smoothgrad = []
    all_gradcam    = []
    all_occlusion  = []
    all_lime       = []
    all_images     = []
    all_ages       = []

    for img, age, sex, _ in tqdm(full_loader, desc="Attribution"):
        img = img.to(DEVICE)
        all_vanilla.append(vanilla_gradient(model, img))
        all_smoothgrad.append(smoothgrad(model, img))
        all_gradcam.append(gradcam_hook(img, target_size=INPUT_SHAPE))
        all_occlusion.append(occlusion_sensitivity_3d(model, img))
        all_lime.append(lime_3d(model, img))
        all_images.append(img.squeeze().cpu().numpy())
        all_ages.append(age.item())

    gradcam_hook.remove_hooks()
    ages_arr = np.array(all_ages)

    methods = build_methods_dict(
        all_vanilla, all_smoothgrad, all_gradcam, all_occlusion, all_lime
    )

    #  Build bucket labels from fixed boundaries
    bucket_labels = []
    for i in range(len(FIXED_BOUNDARIES) - 1):
        lo = FIXED_BOUNDARIES[i]
        hi = FIXED_BOUNDARIES[i + 1]
        label = f"bucket{i+1}_{lo:.0f}w-{hi:.0f}w"
        bucket_labels.append((label, lo, hi))

    #  Compute and save mean maps per bucket
    print("\nSaving bucket mean maps...")
    for label, lo, hi in bucket_labels:
        # Last bin is inclusive on both ends
        if hi == ages_arr.max() or hi >= 52.0:
            idx = np.where((ages_arr >= lo) & (ages_arr <= hi))[0]
        else:
            idx = np.where((ages_arr >= lo) & (ages_arr < hi))[0]

        n_subjects = len(idx)
        if n_subjects == 0:
            print(f"  [WARNING] No subjects in {label} - skipping")
            continue

        print(f"  {label}: N={n_subjects} subjects  "
              f"(ages {ages_arr[idx].min():.1f}-{ages_arr[idx].max():.1f} w)")

        mean_brain = np.mean([all_images[i] for i in idx], axis=0)
        bucket_dir = os.path.join(bucket_base, label)
        os.makedirs(bucket_dir, exist_ok=True)

        for key, (maps_list, cmap, title) in methods.items():
            mean_sal = np.mean([maps_list[i] for i in idx], axis=0)
            save_path = os.path.join(bucket_dir, f"{key}_mean.png")
            plot_group_mean_on_mean_brain(
                mean_brain, mean_sal,
                title=f"{title} - Age {lo:.0f}-{hi:.0f}w (N={n_subjects})",
                cmap=cmap,
                save_path=save_path,
            )
        print(f"    -> saved {len(methods)} method mean PNGs")

    print(f"\n  All bucket mean maps saved to {bucket_base}/\n")
    return bucket_labels


def regenerate_grid():
    """Call create_age_bucket_grid.py to rebuild the thesis figure."""
    script = os.path.join(os.path.dirname(__file__), "create_age_bucket_grid.py")
    print("Regenerating age_bucket_grid_all_methods.png...")
    result = subprocess.run(
        ["python", script],
        cwd=os.path.dirname(__file__),
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        print("ERROR:", result.stderr)
    else:
        print(result.stdout)
        print("  age_bucket_grid_all_methods.png saved to latex/images/")


if __name__ == "__main__":
    for cfg in ACTIVE_CONFIGS:
        run_rebucket(cfg)

    # Only regenerate the thesis figure from the zscore config
    regenerate_grid()
