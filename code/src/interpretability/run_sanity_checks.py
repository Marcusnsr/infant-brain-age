"""
Implements the "Sanity Checks for Saliency Maps" methodology
(Adebayo et al., NeurIPS 2018).

Two experiments:
  1. Cascading model-parameter randomization
     - Successively re-initialise layers from top (fc2) to bottom (conv1).
     - Track Spearman rank correlation between trained-model maps and each
       cascade step.  A faithful method should show correlation -> 0 as more
       layers are randomised.

  2. Complete randomization
     - Re-initialise ALL weights at once and compare maps.
     - Lower correlation = method depends on learned weights = better.

Outputs (saved to interpretability_outputs/sanity_checks/):
  cascading_spearman_abs.png       cascading_spearman_noabs.png
  cascading_combined.png
  complete_random_bar_spearman_abs.png  complete_random_bar_spearman_noabs.png
  complete_random_bar_combined.png
  saliency_map_grid_trained_vs_random.png
  sanity_check_scores.csv

Run from the repo root:
    python -m src.interpretability.run_sanity_checks
"""

import copy
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from scipy.stats import spearmanr
from tqdm import tqdm

import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

#  Shared modules
from .config import (
    OUTPUT_DIR, DEVICE, INPUT_SHAPE,
    ACTIVE_CONFIGS, set_active_config,
    METHOD_KEYS, METHOD_NAMES, METHOD_CMAPS,
    SANITY_N_SUBJECTS, SANITY_SG_N, SANITY_SG_NOISE,
)
import src.interpretability.config as _cfg
from .model   import load_model, Simple3DCNN
from .dataset import make_loaders
from .methods import (
    vanilla_gradient, smoothgrad, GradCAM3D,
    occlusion_sensitivity_3d, lime_3d,
)
from .visualization import (
    plot_cascading_results,
    plot_complete_randomization_bars,
    plot_sanity_summary,
    save_visual_comparison,
)

SAVE_DIR = os.path.join(OUTPUT_DIR, "sanity_checks")

# Cascading randomization schedule
# Layers ordered from TOP (closest to output) -> BOTTOM (input)
LAYER_SCHEDULE = [
    ("fc2",       ["fc2"]),
    ("fc1",       ["fc1"]),
    ("conv4+bn4", ["conv4", "bn4"]),
    ("conv3+bn3", ["conv3", "bn3"]),
    ("conv2+bn2", ["conv2", "bn2"]),
    ("conv1+bn1", ["conv1", "bn1"]),
]


def _reinit_module(module: nn.Module):
    """Re-initialise all parameters with trunc-normal (mean=0, std=0.01)."""
    for p in module.parameters():
        nn.init.trunc_normal_(p.data, mean=0.0, std=0.01)
    if isinstance(module, nn.BatchNorm3d):
        module.running_mean.zero_()
        module.running_var.fill_(1.0)
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def build_cascaded_models(base_model: Simple3DCNN):
    """
    Return list of (label, model_copy) with increasingly randomised layers.
    Index 0 = trained (no randomisation).
    """
    models = [("Trained", copy.deepcopy(base_model))]
    cumulative = copy.deepcopy(base_model)
    for label, attr_names in LAYER_SCHEDULE:
        cumulative = copy.deepcopy(cumulative)
        for attr in attr_names:
            _reinit_module(getattr(cumulative, attr))
        cumulative.eval()
        models.append((label, cumulative))
    return models


# Similarity metrics
def spearman_abs(a: np.ndarray, b: np.ndarray) -> float:
    corr, _ = spearmanr(np.abs(a).flatten(), np.abs(b).flatten())
    return float(corr)


def spearman_signed(a: np.ndarray, b: np.ndarray) -> float:
    corr, _ = spearmanr(a.flatten(), b.flatten())
    return float(corr)


# Compute all 5 maps (with adjustable SmoothGrad settings for speed)
def compute_all_maps(model: nn.Module, img_tensor: torch.Tensor) -> dict:
    gc = GradCAM3D(model, model.conv4)
    maps = {
        "vanilla":    vanilla_gradient(model, img_tensor),
        "smoothgrad": smoothgrad(model, img_tensor,
                                 n_samples=SANITY_SG_N, noise_level=SANITY_SG_NOISE),
        "gradcam":    gc(img_tensor, target_size=INPUT_SHAPE),
        "occlusion":  occlusion_sensitivity_3d(model, img_tensor),
        "lime":       lime_3d(model, img_tensor),
    }
    gc.remove()
    return maps


# EXPERIMENT 1 - Cascading randomization
def run_cascading_experiment(trained_model, test_loader, test_ds):
    print("\n" + "=" * 65)
    print("  EXPERIMENT 1 - Cascading Model Randomization Test")
    print("=" * 65)

    cascade_models = build_cascaded_models(trained_model)
    x_labels       = [lbl for lbl, _ in cascade_models]
    n_steps        = len(cascade_models)

    corrs_abs    = {m: [[] for _ in range(n_steps)] for m in METHOD_KEYS}
    corrs_signed = {m: [[] for _ in range(n_steps)] for m in METHOD_KEYS}

    for img, age, sex, path in tqdm(test_loader, desc="Cascading test"):
        img      = img.to(DEVICE)
        ref_maps = compute_all_maps(trained_model, img)

        for m in METHOD_KEYS:
            corrs_abs[m][0].append(1.0)
            corrs_signed[m][0].append(1.0)

        for step_idx, (lbl, rand_model) in enumerate(cascade_models[1:], start=1):
            rand_model.to(DEVICE)
            rand_maps = compute_all_maps(rand_model, img)
            for m in METHOD_KEYS:
                corrs_abs[m][step_idx].append(spearman_abs(ref_maps[m], rand_maps[m]))
                corrs_signed[m][step_idx].append(spearman_signed(ref_maps[m], rand_maps[m]))
            rand_model.cpu()

    mean_abs    = {m: [np.mean(corrs_abs[m][s])    for s in range(n_steps)] for m in METHOD_KEYS}
    mean_signed = {m: [np.mean(corrs_signed[m][s]) for s in range(n_steps)] for m in METHOD_KEYS}
    sem_abs     = {m: [np.std(corrs_abs[m][s]) / max(len(corrs_abs[m][s]) ** 0.5, 1)
                       for s in range(n_steps)] for m in METHOD_KEYS}
    sem_signed  = {m: [np.std(corrs_signed[m][s]) / max(len(corrs_signed[m][s]) ** 0.5, 1)
                       for s in range(n_steps)] for m in METHOD_KEYS}

    plot_cascading_results(
        mean_abs, mean_signed, sem_abs, sem_signed,
        x_labels, METHOD_KEYS, METHOD_NAMES,
        n_subjects=len(test_ds),
        save_dir=SAVE_DIR,
    )
    print("  Saved cascading plots.")
    return mean_abs, mean_signed, x_labels


# EXPERIMENT 2 - Complete randomization
def run_complete_randomization_experiment(trained_model, test_loader):
    print("\n" + "=" * 65)
    print("  EXPERIMENT 2 - Complete Randomization Test")
    print("=" * 65)

    random_model = copy.deepcopy(trained_model)
    for module in random_model.modules():
        if isinstance(module, (nn.Conv3d, nn.Linear)):
            nn.init.trunc_normal_(module.weight, mean=0.0, std=0.01)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm3d):
            module.running_mean.zero_()
            module.running_var.fill_(1.0)
            if module.weight is not None:
                nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    random_model.eval().to(DEVICE)

    corrs_abs    = {m: [] for m in METHOD_KEYS}
    corrs_signed = {m: [] for m in METHOD_KEYS}
    vis_img_np, vis_trained, vis_random = None, None, None

    for subj_i, (img, _, _, _) in enumerate(
            tqdm(test_loader, desc="Complete randomization")):
        img = img.to(DEVICE)

        trained_maps = compute_all_maps(trained_model, img)
        random_maps  = compute_all_maps(random_model, img)

        for m in METHOD_KEYS:
            corrs_abs[m].append(spearman_abs(trained_maps[m], random_maps[m]))
            corrs_signed[m].append(spearman_signed(trained_maps[m], random_maps[m]))

        if subj_i == 0:
            vis_img_np  = img.squeeze().cpu().numpy()
            vis_trained = trained_maps
            vis_random  = random_maps

    random_model.cpu()

    mean_abs_vals    = {m: float(np.mean(corrs_abs[m]))    for m in METHOD_KEYS}
    mean_signed_vals = {m: float(np.mean(corrs_signed[m])) for m in METHOD_KEYS}
    std_abs_vals     = {m: float(np.std(corrs_abs[m]))     for m in METHOD_KEYS}
    std_signed_vals  = {m: float(np.std(corrs_signed[m]))  for m in METHOD_KEYS}

    plot_complete_randomization_bars(
        mean_abs_vals, mean_signed_vals,
        std_abs_vals, std_signed_vals,
        METHOD_KEYS, METHOD_NAMES, SAVE_DIR,
    )

    save_visual_comparison(
        vis_img_np, vis_trained, vis_random,
        METHOD_KEYS, METHOD_NAMES, METHOD_CMAPS, SAVE_DIR,
    )
    print("  Saved complete-randomization plots.")
    return mean_abs_vals, mean_signed_vals, std_abs_vals, std_signed_vals


# Summary CSV + printout
def save_summary_csv(mean_abs_c, mean_sig_c, std_abs_c, std_sig_c,
                     mean_abs_casc, mean_sig_casc, x_labels):
    rows = []
    for m in METHOD_KEYS:
        rows.append({
            "method":                             METHOD_NAMES[m],
            "complete_rand_spearman_abs_mean":    mean_abs_c[m],
            "complete_rand_spearman_abs_std":     std_abs_c[m],
            "complete_rand_spearman_signed_mean": mean_sig_c[m],
            "complete_rand_spearman_signed_std":  std_sig_c[m],
            "cascade_final_spearman_abs":         mean_abs_casc[m][-1],
            "cascade_final_spearman_signed":      mean_sig_casc[m][-1],
            "passes_sanity_check": (
                "YES" if abs(mean_abs_c[m]) < 0.5 else
                ("BORDERLINE" if abs(mean_abs_c[m]) < 0.7 else "NO")
            ),
        })
    df = pd.DataFrame(rows)
    csv_path = os.path.join(SAVE_DIR, "sanity_check_scores.csv")
    df.to_csv(csv_path, index=False, float_format="%.4f")
    print(f"\n  Saved: sanity_check_scores.csv")
    print(df.to_string(index=False))
    return df


def print_interpretation(df):
    print("\n" + "=" * 65)
    print("  SANITY CHECK INTERPRETATION")
    print("=" * 65)
    for _, row in df.iterrows():
        status = row["passes_sanity_check"]
        icon   = "" if status == "YES" else ("~" if status == "BORDERLINE" else "")
        print(f"  {icon} {row['method']:<26}  "
              f"abs_corr={row['complete_rand_spearman_abs_mean']:.3f}  "
              f"signed_corr={row['complete_rand_spearman_signed_mean']:.3f}  "
              f"-> {status}")
    print()


# Main
def main():
    for config_key in ACTIVE_CONFIGS:
        set_active_config(config_key)
        _main_impl()


def _main_impl():
    global OUTPUT_DIR, SAVE_DIR
    OUTPUT_DIR = _cfg.OUTPUT_DIR
    SAVE_DIR   = os.path.join(OUTPUT_DIR, "sanity_checks")
    os.makedirs(SAVE_DIR, exist_ok=True)

    (df_test, test_ds, test_loader, *_) = make_loaders(
        n_subjects=SANITY_N_SUBJECTS
    )
    print(f"Sanity-check subjects: {len(test_ds)}")

    _, trained_model = load_model()

    mean_abs_casc, mean_sig_casc, x_labels = run_cascading_experiment(
        trained_model, test_loader, test_ds
    )
    mean_abs_c, mean_sig_c, std_abs_c, std_sig_c = (
        run_complete_randomization_experiment(trained_model, test_loader)
    )

    df = save_summary_csv(
        mean_abs_c, mean_sig_c, std_abs_c, std_sig_c,
        mean_abs_casc, mean_sig_casc, x_labels,
    )
    plot_sanity_summary(df, SAVE_DIR)
    print_interpretation(df)
    print(f"\n  All sanity-check outputs saved to: {SAVE_DIR}")


if __name__ == "__main__":
    main()
