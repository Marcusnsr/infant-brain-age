"""
Load every test-set image and record the fill-value statistics that are used
in the ablation / segmentation-attention analyses:

  fill_0    = 0.0                        (constant - same for all subjects)
  fill_max  = max of all image voxels
  fill_mean = mean of non-zero (brain) voxels
  fill_std  = std  of non-zero (brain) voxels   (bonus: useful context)
  n_nonzero = number of non-zero voxels          (proxy for brain size)

All images are normalised with MONAI's NormalizeIntensityd(nonzero=True),
so brain voxels have mean ~ 0, std ~ 1 and background stays at 0.
This means fill_mean ~ 0 for all subjects - confirmed in the CSV.

Output
interpretability_outputs/fill_value_statistics.csv

Run from the repo root:
    python -m src.interpretability.compute_fill_values
"""

import os
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

#  Make sure the repo root is on sys.path when run as a script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from src.interpretability.config  import OUTPUT_DIR, N_SUBJECTS, ACTIVE_CONFIGS, set_active_config
import src.interpretability.config as _cfg
from src.interpretability.dataset import make_loaders


def main():
    for config_key in ACTIVE_CONFIGS:
        set_active_config(config_key)
        _main_impl()


def _main_impl():
    global OUTPUT_DIR
    OUTPUT_DIR = _cfg.OUTPUT_DIR

    (df_test, test_ds, test_loader, *_) = make_loaders(n_subjects=N_SUBJECTS)

    rows = []
    for img, age, sex, path in tqdm(test_loader, desc="Computing fill-value stats"):
        img_np  = img.squeeze().cpu().numpy()
        fname   = os.path.basename(path[0])
        age_val = age.item()
        sex_str = "Male" if sex.item() == 1 else "Female"

        brain   = img_np[img_np != 0]
        n_nz    = int(brain.size)
        fill_max  = float(brain.max())  if n_nz > 0 else 0.0
        fill_mean = float(brain.mean()) if n_nz > 0 else 0.0
        fill_std  = float(brain.std())  if n_nz > 0 else 0.0

        rows.append({
            "filename":    fname,
            "true_age_w":  round(age_val, 2),
            "sex":         sex_str,
            "fill_0":      0.0,
            "fill_max":    round(fill_max,  4),
            "fill_mean":   round(fill_mean, 6),
            "fill_std":    round(fill_std,  4),
            "n_brain_voxels": n_nz,
            "total_voxels":   img_np.size,
            "brain_fraction": round(n_nz / img_np.size, 4),
        })

    df = pd.DataFrame(rows)

    #  Summary statistics
    print("\n" + "=" * 75)
    print("  FILL-VALUE STATISTICS  (post-normalisation image space)")
    print("=" * 75)
    print(f"\n  {'Filename':<45} {'Age':>6} {'fill_max':>9} {'fill_mean':>11}")
    print("  " + "-" * 75)
    for _, r in df.iterrows():
        print(f"  {r['filename']:<45} {r['true_age_w']:>6.1f}w "
              f"{r['fill_max']:>9.4f} {r['fill_mean']:>11.6f}")

    print("\n  Summary across all test subjects:")
    print(f"    fill_max  - min: {df['fill_max'].min():.4f}  "
          f"max: {df['fill_max'].max():.4f}  "
          f"mean: {df['fill_max'].mean():.4f}  "
          f"std: {df['fill_max'].std():.4f}")
    print(f"    fill_mean - min: {df['fill_mean'].min():.6f}  "
          f"max: {df['fill_mean'].max():.6f}  "
          f"mean: {df['fill_mean'].mean():.6f}  "
          f"std: {df['fill_mean'].std():.6f}")
    print(f"    fill_std  - mean: {df['fill_std'].mean():.4f}  "
          f"(should be ~ 1.0 after NormalizeIntensityd)")
    print(f"    brain_fraction - mean: {df['brain_fraction'].mean():.3f}  "
          f"({df['n_brain_voxels'].mean():.0f} / {df['total_voxels'].iloc[0]} voxels on average)")

    print(f"\n  NOTE: fill_mean ~ 0 for all subjects because NormalizeIntensityd")
    print(f"        centres non-zero voxels to mean=0, std=1.  The most")
    print(f"        informative contrast is fill_0 vs fill_max.")

    #  Save CSV
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUTPUT_DIR, "fill_value_statistics.csv")
    df.to_csv(csv_path, index=False, float_format="%.6f")
    print(f"\n  Saved: {csv_path}")


if __name__ == "__main__":
    main()
