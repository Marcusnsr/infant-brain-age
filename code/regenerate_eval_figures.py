"""
Regenerates all model evaluation figures using the saved checkpoint,
ensuring numbers match between plots and thesis text.

Generates:
  latex/images/test_scatter.png      - predicted vs true (test set)
  latex/images/test_mae_buckets.png  - MAE per 5-wk bucket (test set)
  latex/images/bias_slope_comparison.png - train/val slope comparison
  latex/images/best_model_eval.png   - combined summary
"""

import os, sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd,
    ResizeWithPadOrCropd, NormalizeIntensityd,
)

BASE     = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE, "labels.csv")
DATA_DIR = os.path.join(BASE, "data_processed")
CKPT     = os.path.join(BASE, "models", "checkpoints_baseline_v2",
                        "baseline-epoch=39-val_mae=3.52.ckpt")
OUT_DIR  = os.path.join(BASE, "latex", "images")
SHAPE    = (96, 96, 96)


#  Model
class Simple3DCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv3d(1, 16, 3, padding=1); self.bn1 = nn.BatchNorm3d(16); self.pool1 = nn.MaxPool3d(2)
        self.conv2 = nn.Conv3d(16, 32, 3, padding=1); self.bn2 = nn.BatchNorm3d(32); self.pool2 = nn.MaxPool3d(2)
        self.conv3 = nn.Conv3d(32, 64, 3, padding=1); self.bn3 = nn.BatchNorm3d(64); self.pool3 = nn.MaxPool3d(2)
        self.conv4 = nn.Conv3d(64, 128, 3, padding=1); self.bn4 = nn.BatchNorm3d(128); self.pool4 = nn.MaxPool3d(2)
        self.gap = nn.AdaptiveAvgPool3d(1)
        self.fc1 = nn.Linear(128, 64); self.dropout = nn.Dropout(0.3); self.fc2 = nn.Linear(64, 1)
    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))
        x = self.gap(x).view(x.size(0), -1)
        return self.fc2(self.dropout(F.relu(self.fc1(x))))


class BrainAgeSystem(pl.LightningModule):
    def __init__(self, lr=1e-4, weight_decay=1e-2):
        super().__init__()
        self.save_hyperparameters()
        self.model = Simple3DCNN()
        self.loss_fn = nn.L1Loss()
    def forward(self, x):
        return self.model(x)


#  Dataset
class BrainAgeDataset(Dataset):
    def __init__(self, df, data_dir, transform):
        self.df = df.reset_index(drop=True)
        self.data_dir = data_dir
        self.transform = transform
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        subj = str(row["subject_id"]).zfill(2) if row["dataset"] == "Turesky" else str(row["subject_id"])
        fn   = f"{row['dataset']}_{subj}_{row['session_id']}_T1w.nii.gz"
        path = os.path.join(self.data_dir, row["split"], fn)
        age  = torch.tensor(float(row["corrected_age_weeks"]), dtype=torch.float32)
        d    = self.transform({"image": path, "age": age})
        return d["image"], age


def make_transforms():
    return Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        ResizeWithPadOrCropd(keys=["image"], spatial_size=SHAPE, mode="constant"),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
    ])


def run_inference(model, df, device):
    ds     = BrainAgeDataset(df, DATA_DIR, make_transforms())
    loader = DataLoader(ds, batch_size=4, num_workers=0)
    model.eval().to(device)
    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, ages in loader:
            preds = model(imgs.to(device)).squeeze(1).cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(ages.numpy())
    return np.array(y_true), np.array(y_pred)


#  Plotting helpers
def plot_scatter(y_true, y_pred, mae, r2, title, path):
    fig, ax = plt.subplots(figsize=(7, 7), dpi=150)
    ax.scatter(y_true, y_pred, color="steelblue", alpha=0.7, edgecolors="k", s=60, zorder=3)
    lim = [min(y_true.min(), y_pred.min()) - 2, max(y_true.max(), y_pred.max()) + 2]
    ax.plot(lim, lim, "k--", linewidth=1.5, label="Perfect prediction")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("True Age (Weeks)", fontsize=13)
    ax.set_ylabel("Predicted Age (Weeks)", fontsize=13)
    ax.set_title(f"{title}\nMAE = {mae:.2f} weeks  |  R² = {r2:.3f}", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {os.path.basename(path)}  MAE={mae:.2f}  R2={r2:.3f}")


def plot_mae_buckets(y_true, y_pred, title, path, step=5):
    errors = np.abs(y_true - y_pred)
    bins   = np.arange(np.floor(y_true.min()), np.ceil(y_true.max()) + step, step)
    labels = [f"{int(b)}-{int(b+step)}" for b in bins[:-1]]
    bucket = pd.cut(y_true, bins=bins, labels=labels, include_lowest=True)
    stats  = pd.DataFrame({"err": errors, "bucket": bucket}).groupby("bucket", observed=False)["err"].agg(
        MAE="mean", std="std", n="count").reset_index()

    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    bars = ax.bar(range(len(stats)), stats["MAE"], color="steelblue",
                  yerr=stats["std"].fillna(0), capsize=4, edgecolor="k", alpha=0.85)
    for i, (_, row) in enumerate(stats.iterrows()):
        if row["n"] > 0:
            ax.text(i, row["MAE"] + 0.15, f"n={int(row['n'])}", ha="center", fontsize=9)
    ax.set_xticks(range(len(stats)))
    ax.set_xticklabels(stats["bucket"], rotation=40, ha="right")
    ax.set_xlabel("Age Bucket (Weeks)", fontsize=12)
    ax.set_ylabel("MAE (Weeks)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {os.path.basename(path)}")


def plot_slope_comparison(y_true_tr, y_pred_tr, y_true_val, y_pred_val, path):
    def fit_slope(yt, yp):
        coeffs = np.polyfit(yt, yp, 1)
        return coeffs[0], np.poly1d(coeffs)

    m_tr, f_tr   = fit_slope(y_true_tr,  y_pred_tr)
    m_val, f_val = fit_slope(y_true_val, y_pred_val)

    fig, ax = plt.subplots(figsize=(8, 7), dpi=150)
    ax.scatter(y_true_tr,  y_pred_tr,  color="steelblue", alpha=0.5, s=30, label="Train")
    ax.scatter(y_true_val, y_pred_val, color="darkorange", alpha=0.8, s=50, marker="x", linewidths=1.5, label="Validation")

    x_r = np.linspace(min(y_true_tr.min(), y_true_val.min()),
                      max(y_true_tr.max(), y_true_val.max()), 100)
    ax.plot(x_r, f_tr(x_r),  color="steelblue",  lw=2,  label=f"Train fit  m = {m_tr:.2f}")
    ax.plot(x_r, f_val(x_r), color="darkorange",  lw=2,  label=f"Val fit    m = {m_val:.2f}")
    ax.plot(x_r, x_r,        "k--", lw=1.5, label="Ideal (m = 1.0)")

    ax.set_xlabel("True Age (Weeks)", fontsize=13)
    ax.set_ylabel("Predicted Age (Weeks)", fontsize=13)
    ax.set_title("Prediction Slopes: Training vs Validation\n"
                 f"Train m = {m_tr:.2f}  |  Val m = {m_val:.2f}  |  Ideal m = 1.0",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {os.path.basename(path)}  train_m={m_tr:.2f}  val_m={m_val:.2f}")
    return m_tr, m_val


#  Main
if __name__ == "__main__":
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading model ...")
    model = BrainAgeSystem.load_from_checkpoint(CKPT, weights_only=False)
    model.eval()

    df = pd.read_csv(CSV_PATH, dtype={"subject_id": str, "session_id": str})
    df["corrected_age_weeks"] = df["corrected_age_weeks"].astype(float)

    train_df = df[df["split"] == "train"]
    val_df   = df[df["split"] == "validation"]
    test_df  = df[df["split"] == "test"]

    print(f"Split sizes - train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")

    print("\nRunning inference on train ...")
    yt_tr, yp_tr = run_inference(model, train_df, device)

    print("Running inference on validation ...")
    yt_val, yp_val = run_inference(model, val_df, device)

    print("Running inference on test ...")
    yt_te, yp_te = run_inference(model, test_df, device)

    mae_val  = mean_absolute_error(yt_val, yp_val)
    mae_test = mean_absolute_error(yt_te,  yp_te)
    r2_test  = r2_score(yt_te, yp_te)
    print(f"\nVal MAE={mae_val:.2f}  Test MAE={mae_test:.2f}  Test R2={r2_test:.3f}")

    print("\nGenerating figures ...")

    # 1. Test scatter
    plot_scatter(yt_te, yp_te, mae_test, r2_test,
                 "Predicted vs True Age - Test Set",
                 os.path.join(OUT_DIR, "test_scatter.png"))

    # 2. Test MAE buckets
    plot_mae_buckets(yt_te, yp_te,
                     "MAE by Age Bucket - Test Set (N=24)",
                     os.path.join(OUT_DIR, "test_mae_buckets.png"))

    # 3. Bias / slope comparison (train vs val)
    m_tr, m_val = plot_slope_comparison(yt_tr, yp_tr, yt_val, yp_val,
                                        os.path.join(OUT_DIR, "bias_slope_comparison.png"))

    # 4. best_model_eval (scatter + mae buckets side by side for test set)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
    fig.suptitle(f"Final Model Evaluation - Test Set (N={len(test_df)})\n"
                 f"MAE = {mae_test:.2f} weeks  |  R² = {r2_test:.3f}",
                 fontsize=14, fontweight="bold")

    # scatter
    lim = [min(yt_te.min(), yp_te.min())-2, max(yt_te.max(), yp_te.max())+2]
    axes[0].scatter(yt_te, yp_te, color="steelblue", alpha=0.7, edgecolors="k", s=60, zorder=3)
    axes[0].plot(lim, lim, "k--", lw=1.5)
    axes[0].set_xlim(lim); axes[0].set_ylim(lim)
    axes[0].set_xlabel("True Age (Weeks)"); axes[0].set_ylabel("Predicted Age (Weeks)")
    axes[0].set_title("Predicted vs True Age"); axes[0].grid(True, alpha=0.3)

    # buckets
    errors = np.abs(yt_te - yp_te); step = 5
    bins   = np.arange(np.floor(yt_te.min()), np.ceil(yt_te.max())+step, step)
    lbls   = [f"{int(b)}-{int(b+step)}" for b in bins[:-1]]
    bkt    = pd.cut(yt_te, bins=bins, labels=lbls, include_lowest=True)
    st     = pd.DataFrame({"err":errors,"bkt":bkt}).groupby("bkt",observed=False)["err"].agg(
        MAE="mean",std="std",n="count").reset_index()
    axes[1].bar(range(len(st)), st["MAE"], color="steelblue",
                yerr=st["std"].fillna(0), capsize=4, edgecolor="k", alpha=0.85)
    for i, (_, row) in enumerate(st.iterrows()):
        if row["n"]>0:
            axes[1].text(i, row["MAE"]+0.15, f"n={int(row['n'])}", ha="center", fontsize=9)
    axes[1].set_xticks(range(len(st)))
    axes[1].set_xticklabels(st["bkt"], rotation=40, ha="right")
    axes[1].set_xlabel("Age Bucket (Weeks)"); axes[1].set_ylabel("MAE (Weeks)")
    axes[1].set_title("MAE by Age Bucket"); axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "best_model_eval.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved best_model_eval.png")

    print("\n All figures regenerated.")
    print(f"  Val MAE  = {mae_val:.2f} weeks")
    print(f"  Test MAE = {mae_test:.2f} weeks  R² = {r2_test:.3f}")
    print(f"  Train slope m = {m_tr:.2f}  |  Val slope m = {m_val:.2f}")
