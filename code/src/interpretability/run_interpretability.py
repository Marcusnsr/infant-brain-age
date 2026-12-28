"""
Main interpretability analysis.

Steps
1. Per-subject saliency maps (test set)          -> individual/
2. Faithfulness evaluation (Deletion & Insertion AUC) -> faithfulness/
3. Full-dataset attributions (all subjects)
4. Overall group-mean maps                        -> group/
5. Age-bucket analysis                            -> age_buckets/
6. Gender comparison                              -> gender/
7. Age-group difference maps                      -> differences/
8. Pairwise Dice overlap summary                  -> group/dice_overlap_matrix.png

Run from the repo root:
    python -m src.interpretability.run_interpretability
or from src/interpretability/:
    python run_interpretability.py
"""

import os
import itertools
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel
from tqdm import tqdm

import torch

warnings.filterwarnings("ignore")

#  Shared modules
from .config import (
    OUTPUT_DIR, MAIN_SUBDIRS, DEVICE, INPUT_SHAPE,
    N_AGE_BUCKETS, FAITH_STEPS, METHOD_KEYS, METHOD_NAMES, METHOD_CMAPS,
    ACTIVE_CONFIGS, set_active_config,
)
import src.interpretability.config as _cfg
from .model   import load_model
from .dataset import make_loaders
from .methods import (
    vanilla_gradient, smoothgrad, GradCAM3D,
    occlusion_sensitivity_3d, lime_3d,
    build_methods_dict,
)
from .visualization import (
    overlay_heatmap_3planes,
    plot_group_mean_on_mean_brain,
    plot_difference_map,
    plot_age_bucket_summary,
    plot_faithfulness_curves,
    plot_dice_heatmap,
    get_plane_slices,
    _norm,
)



# Step 1 - Per-subject analysis (test set)
def run_per_subject_analysis(brain_age_system, model, test_loader):
    """
    Compute all 5 saliency maps for every test subject and save individual
    overlay plots.  Returns *test_results* dict used by faithfulness eval.
    """
    gradcam_hook = GradCAM3D(model, model.conv4)
    results = {k: [] for k in
               ("vanilla", "smoothgrad", "gradcam", "occlusion", "lime",
                "images", "ages", "sexes", "paths")}

    method_cfg = [
        ("vanilla",    None,       METHOD_CMAPS["vanilla"],    METHOD_NAMES["vanilla"]),
        ("smoothgrad", None,       METHOD_CMAPS["smoothgrad"], METHOD_NAMES["smoothgrad"]),
        ("gradcam",    None,       METHOD_CMAPS["gradcam"],    METHOD_NAMES["gradcam"] + " (conv4)"),
        ("occlusion",  None,       METHOD_CMAPS["occlusion"],  METHOD_NAMES["occlusion"]),
        ("lime",       None,       METHOD_CMAPS["lime"],       METHOD_NAMES["lime"] + " (3-D Supervoxel)"),
    ]

    for img, age, sex, path in tqdm(test_loader, desc="Per-subject maps"):
        img     = img.to(DEVICE)
        img_np  = img.squeeze().cpu().numpy()
        age_val = age.item()
        sex_val = sex.item()
        fname   = os.path.basename(path[0])

        with torch.no_grad():
            pred_val = brain_age_system(img).item()

        subj_info = (
            f"True: {age_val:.1f}w  |  Pred: {pred_val:.1f}w  |  "
            f"{'Male' if sex_val == 1 else 'Female'}  |  {fname}"
        )

        sal_v   = vanilla_gradient(model, img)
        sal_sg  = smoothgrad(model, img)
        sal_gc  = gradcam_hook(img, target_size=INPUT_SHAPE)
        sal_occ = occlusion_sensitivity_3d(model, img)
        sal_l   = lime_3d(model, img)

        for key, sal, cmap, title in zip(
            ["vanilla", "smoothgrad", "gradcam", "occlusion", "lime"],
            [sal_v, sal_sg, sal_gc, sal_occ, sal_l],
            [METHOD_CMAPS[k] for k in METHOD_KEYS],
            [METHOD_NAMES["vanilla"],
             METHOD_NAMES["smoothgrad"],
             METHOD_NAMES["gradcam"] + " (conv4)",
             METHOD_NAMES["occlusion"],
             METHOD_NAMES["lime"] + " (3-D Supervoxel)"],
        ):
            overlay_heatmap_3planes(
                img_np, sal,
                title=title, subject_info=subj_info, cmap=cmap,
                save_path=os.path.join(
                    OUTPUT_DIR, "individual", key, f"{key}_{fname}.png"),
            )
            results[key].append(sal)

        results["images"].append(img_np)
        results["ages"].append(age_val)
        results["sexes"].append(sex_val)
        results["paths"].append(path[0])

    gradcam_hook.remove_hooks()
    return results


# Step 2 - Faithfulness evaluation
def _deletion_curve(model, img_np, sal, steps=FAITH_STEPS):
    model.eval()
    flat_sal   = sal.flatten()
    n_voxels   = flat_sal.size
    sorted_idx = np.argsort(flat_sal)[::-1]

    full_t = torch.tensor(img_np, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred_full = model(full_t).item()

    percentages = np.linspace(1 / steps, 1.0, steps)
    errors      = np.zeros(steps, dtype=np.float32)

    for s_idx, pct in enumerate(percentages):
        n_del = int(pct * n_voxels)
        masked_flat = img_np.flatten().copy()
        masked_flat[sorted_idx[:n_del]] = 0.0
        masked_t = torch.tensor(
            masked_flat.reshape(img_np.shape), dtype=torch.float32
        ).unsqueeze(0).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            errors[s_idx] = abs(model(masked_t).item() - pred_full)

    return errors


def _insertion_curve(model, img_np, sal, steps=FAITH_STEPS):
    model.eval()
    flat_sal   = sal.flatten()
    n_voxels   = flat_sal.size
    sorted_idx = np.argsort(flat_sal)[::-1]

    full_t = torch.tensor(img_np, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred_full = model(full_t).item()

    percentages  = np.linspace(1 / steps, 1.0, steps)
    similarities = np.zeros(steps, dtype=np.float32)

    for s_idx, pct in enumerate(percentages):
        n_rev       = int(pct * n_voxels)
        revealed_f  = np.zeros(n_voxels, dtype=np.float32)
        img_flat    = img_np.flatten()
        revealed_f[sorted_idx[:n_rev]] = img_flat[sorted_idx[:n_rev]]
        rev_t = torch.tensor(
            revealed_f.reshape(img_np.shape), dtype=torch.float32
        ).unsqueeze(0).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            pred_r = model(rev_t).item()
        rel_err = abs(pred_r - pred_full) / (abs(pred_full) + 1e-8)
        similarities[s_idx] = max(0.0, 1.0 - rel_err)

    return similarities


def run_faithfulness_evaluation(model, test_results):
    """Compute Deletion-AUC and Insertion-AUC for every method × test subject."""
    n_subjects = len(test_results["images"])
    steps      = FAITH_STEPS
    pct_axis   = np.linspace(100 / steps, 100, steps)
    save_dir   = os.path.join(OUTPUT_DIR, "faithfulness")

    del_curves = {m: np.zeros((n_subjects, steps)) for m in METHOD_KEYS}
    ins_curves = {m: np.zeros((n_subjects, steps)) for m in METHOD_KEYS}

    print(f"  Computing faithfulness for {n_subjects} subjects "
          f"× {len(METHOD_KEYS)} methods × {steps} steps ...")

    for subj_i in tqdm(range(n_subjects), desc="Faithfulness"):
        img_np = test_results["images"][subj_i]
        for m in METHOD_KEYS:
            sal = test_results[m][subj_i]
            del_curves[m][subj_i] = _deletion_curve(model, img_np, sal, steps)
            ins_curves[m][subj_i] = _insertion_curve(model, img_np, sal, steps)

    del_mean = {m: del_curves[m].mean(axis=0) for m in METHOD_KEYS}
    ins_mean = {m: ins_curves[m].mean(axis=0) for m in METHOD_KEYS}
    del_sem  = {m: del_curves[m].std(axis=0) / max(n_subjects ** 0.5, 1) for m in METHOD_KEYS}
    ins_sem  = {m: ins_curves[m].std(axis=0) / max(n_subjects ** 0.5, 1) for m in METHOD_KEYS}
    del_auc  = {m: np.trapz(del_mean[m], pct_axis) / 100 for m in METHOD_KEYS}
    ins_auc  = {m: np.trapz(ins_mean[m], pct_axis) / 100 for m in METHOD_KEYS}

    plot_faithfulness_curves(
        pct_axis, del_mean, del_sem, ins_mean, ins_sem,
        del_auc, ins_auc, METHOD_KEYS, METHOD_NAMES, save_dir,
    )

    # CSV
    rows = []
    for m in METHOD_KEYS:
        per_del = np.trapz(del_curves[m], pct_axis, axis=1) / 100
        per_ins = np.trapz(ins_curves[m], pct_axis, axis=1) / 100
        rows.append({
            "method":       METHOD_NAMES[m],
            "del_auc_mean": del_auc[m],
            "del_auc_std":  per_del.std(),
            "ins_auc_mean": ins_auc[m],
            "ins_auc_std":  per_ins.std(),
        })
    faith_df = pd.DataFrame(rows).sort_values("del_auc_mean", ascending=False)
    faith_df.to_csv(
        os.path.join(save_dir, "faithfulness_scores.csv"),
        index=False, float_format="%.4f",
    )

    # Pairwise significance
    print("\n  Pairwise paired t-test on Deletion-AUC:")
    print(f"  {'Method A':<22} {'Method B':<22} {'t-stat':>8}  {'p-value':>8}")
    print("  " + "-" * 64)
    for ma, mb in itertools.combinations(METHOD_KEYS, 2):
        per_del_a = np.trapz(del_curves[ma], pct_axis, axis=1) / 100
        per_del_b = np.trapz(del_curves[mb], pct_axis, axis=1) / 100
        t_stat, p_val = ttest_rel(per_del_a, per_del_b)
        sig = " *" if p_val < 0.05 else ""
        print(f"  {METHOD_NAMES[ma]:<22} {METHOD_NAMES[mb]:<22} "
              f"{t_stat:>8.3f}  {p_val:>8.4f}{sig}")

    print(f"\n  Faithfulness results:\n{faith_df.to_string(index=False)}")
    print(f"\n  Saved to: {save_dir}/")


# Step 3 - Full-dataset attributions
def collect_all_attributions(model, full_loader):
    """Run all 5 methods on every subject (train + val + test)."""
    gradcam_hook   = GradCAM3D(model, model.conv4)
    all_vanilla    = []
    all_smoothgrad = []
    all_gradcam    = []
    all_occlusion  = []
    all_lime       = []
    all_images     = []
    all_ages       = []
    all_sexes      = []

    for img, age, sex, _ in tqdm(full_loader, desc="Full-dataset attribution"):
        img = img.to(DEVICE)
        all_vanilla.append(vanilla_gradient(model, img))
        all_smoothgrad.append(smoothgrad(model, img))
        all_gradcam.append(gradcam_hook(img, target_size=INPUT_SHAPE))
        all_occlusion.append(occlusion_sensitivity_3d(model, img))
        all_lime.append(lime_3d(model, img))
        all_images.append(img.squeeze().cpu().numpy())
        all_ages.append(age.item())
        all_sexes.append(sex.item())

    gradcam_hook.remove_hooks()
    return (all_vanilla, all_smoothgrad, all_gradcam, all_occlusion, all_lime,
            all_images, all_ages, all_sexes)


# Step 4 - Overall group-mean maps
def run_overall_group_maps(methods, brain_images):
    mean_brain = np.mean(brain_images, axis=0)
    n          = len(brain_images)
    for key, (maps_list, cmap, title) in methods.items():
        mean_sal = np.mean(maps_list, axis=0)
        plot_group_mean_on_mean_brain(
            mean_brain, mean_sal,
            title=f"{title} - Overall Group Mean (N={n})",
            cmap=cmap,
            save_path=os.path.join(
                OUTPUT_DIR, "group", key, f"group_mean_{key}.png"),
        )
        print(f"  Saved: group/{key}/group_mean_{key}.png")


# Step 5 - Age-bucket analysis
def run_age_bucket_analysis(methods, brain_images, ages):
    ages_arr    = np.array(ages)
    # Fixed myelination-stage bins aligned with NIBS-CP / HIM analysis
    boundaries  = np.array([0.0, 25.0, 33.0, 41.0, 52.0])

    bucket_labels = []
    for i in range(N_AGE_BUCKETS):
        lo    = boundaries[i]
        hi    = boundaries[i + 1]
        label = f"bucket{i+1}_{lo:.0f}w-{hi:.0f}w"
        bucket_labels.append((label, lo, hi))

    bucket_means = {m: {} for m in methods}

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
        bucket_dir = os.path.join(OUTPUT_DIR, "age_buckets", label)
        os.makedirs(bucket_dir, exist_ok=True)

        for key, (maps_list, cmap, title) in methods.items():
            mean_sal = np.mean([maps_list[i] for i in idx_bucket], axis=0)
            bucket_means[key][label] = mean_sal
            plot_group_mean_on_mean_brain(
                mean_brain, mean_sal,
                title=f"{title} - Age bucket: {lo:.0f}-{hi:.0f} w (N={len(idx_bucket)})",
                cmap=cmap,
                save_path=os.path.join(bucket_dir, f"{key}_mean.png"),
            )
            print(f"  Saved: age_buckets/{label}/{key}_mean.png")

    # Summary figures
    for key, (maps_list, cmap, title) in methods.items():
        valid = [(lbl, lo, hi) for lbl, lo, hi in bucket_labels
                 if lbl in bucket_means[key]]
        plot_age_bucket_summary(
            method_key=key,
            method_title=title,
            cmap=cmap,
            valid_buckets=valid,
            bucket_means=bucket_means[key],
            ages_arr=ages_arr,
            brain_images=brain_images,
            save_path=os.path.join(
                OUTPUT_DIR, "age_buckets", f"{key}_age_bucket_summary.png"),
        )
        print(f"  Saved: age_buckets/{key}_age_bucket_summary.png")

    return bucket_means, bucket_labels, boundaries


# Step 6 - Gender comparison
def run_gender_analysis(methods, brain_images, sexes):
    sexes_arr    = np.array(sexes)
    idx_m        = np.where(sexes_arr == 1)[0]
    idx_f        = np.where(sexes_arr == 0)[0]
    print(f"  Gender groups: Male N={len(idx_m)}, Female N={len(idx_f)}")

    mean_brain_m = np.mean([brain_images[i] for i in idx_m], axis=0)
    mean_brain_f = np.mean([brain_images[i] for i in idx_f], axis=0)

    for key, (maps_list, cmap, title) in methods.items():
        mean_sal_m = np.mean([maps_list[i] for i in idx_m], axis=0)
        mean_sal_f = np.mean([maps_list[i] for i in idx_f], axis=0)

        plot_group_mean_on_mean_brain(
            mean_brain_m, mean_sal_m,
            title=f"{title} - Male (N={len(idx_m)})", cmap=cmap,
            save_path=os.path.join(OUTPUT_DIR, "gender", f"{key}_male.png"),
        )
        plot_group_mean_on_mean_brain(
            mean_brain_f, mean_sal_f,
            title=f"{title} - Female (N={len(idx_f)})", cmap=cmap,
            save_path=os.path.join(OUTPUT_DIR, "gender", f"{key}_female.png"),
        )
        plot_difference_map(
            diff_vol=mean_sal_m - mean_sal_f,
            title=f"{title} - Difference (Male − Female)",
            save_path=os.path.join(
                OUTPUT_DIR, "gender", f"{key}_diff_male_minus_female.png"),
        )
        print(f"  Saved gender maps for {key}")


# Step 7 - Age-group difference maps
def run_age_difference_analysis(methods, bucket_means, bucket_labels):
    valid_labels = [lbl for lbl, _, _ in bucket_labels
                    if any(lbl in bucket_means[m] for m in methods)]

    for key in methods:
        present = [lbl for lbl in valid_labels if lbl in bucket_means[key]]
        _, _, title = methods[key]
        for lbl_a, lbl_b in itertools.combinations(present, 2):
            diff      = bucket_means[key][lbl_a] - bucket_means[key][lbl_b]
            save_name = f"{key}_diff_{lbl_a}_minus_{lbl_b}.png"
            plot_difference_map(
                diff_vol=diff,
                title=f"{title}\n{lbl_a}  minus  {lbl_b}",
                save_path=os.path.join(OUTPUT_DIR, "differences", save_name),
            )
            print(f"  Saved: differences/{save_name}")


# Step 8 - Pairwise Dice overlap summary
def run_dice_summary(methods):
    def top_k_mask(vol, pct=10.0):
        return vol >= np.percentile(vol, 100 - pct)

    def dice(a, b):
        return 2 * (a & b).sum() / (a.sum() + b.sum() + 1e-8)

    keys          = list(methods.keys())
    display_names = [methods[k][2] for k in keys]
    group_means   = [np.mean(methods[k][0], axis=0) for k in keys]

    n  = len(keys)
    dm = np.zeros((n, n))
    for i, j in itertools.product(range(n), range(n)):
        dm[i, j] = dice(top_k_mask(group_means[i]),
                        top_k_mask(group_means[j]))

    plot_dice_heatmap(
        dm, display_names,
        save_path=os.path.join(OUTPUT_DIR, "group", "dice_overlap_matrix.png"),
    )
    print("  Saved: group/dice_overlap_matrix.png")


# Main
def main():
    for config_key in ACTIVE_CONFIGS:
        set_active_config(config_key)
        _main_impl()


def _main_impl():
    global OUTPUT_DIR
    OUTPUT_DIR = _cfg.OUTPUT_DIR
    for sd in MAIN_SUBDIRS:
        os.makedirs(os.path.join(OUTPUT_DIR, sd), exist_ok=True)

    from .config import N_SUBJECTS
    (df_test, test_ds, test_loader,
     df_all,  full_ds, full_loader) = make_loaders(n_subjects=N_SUBJECTS)

    brain_age_system, model = load_model()

    print("\n" + "=" * 60)
    print("  STEP 1 - Per-subject maps (test set)")
    print("=" * 60)
    test_results = run_per_subject_analysis(brain_age_system, model, test_loader)

    print("\n" + "=" * 60)
    print("  STEP 2 - Faithfulness evaluation")
    print("=" * 60)
    run_faithfulness_evaluation(model, test_results)

    print("\n" + "=" * 60)
    print("  STEP 3 - Full-dataset attributions")
    print("=" * 60)
    (all_vanilla, all_smoothgrad, all_gradcam, all_occlusion, all_lime,
     all_images, all_ages, all_sexes) = collect_all_attributions(model, full_loader)

    methods = build_methods_dict(
        all_vanilla, all_smoothgrad, all_gradcam, all_occlusion, all_lime
    )

    print("\n" + "=" * 60)
    print("  STEP 4 - Overall group-mean maps")
    print("=" * 60)
    run_overall_group_maps(methods, all_images)

    print("\n" + "=" * 60)
    print("  STEP 5 - Age-bucket analysis")
    print("=" * 60)
    bucket_means, bucket_labels, _ = run_age_bucket_analysis(
        methods, all_images, all_ages)

    print("\n" + "=" * 60)
    print("  STEP 6 - Gender comparison")
    print("=" * 60)
    run_gender_analysis(methods, all_images, all_sexes)

    print("\n" + "=" * 60)
    print("  STEP 7 - Age-group difference maps")
    print("=" * 60)
    run_age_difference_analysis(methods, bucket_means, bucket_labels)

    print("\n" + "=" * 60)
    print("  STEP 8 - Pairwise Dice overlap")
    print("=" * 60)
    run_dice_summary(methods)

    print(f"\n  All analyses complete.  Outputs -> {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
