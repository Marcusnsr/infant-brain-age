"""
Shared dataset class, MONAI transforms, and data-loading helpers.
Imported by all analysis scripts.
"""

import os
from typing import Optional
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    NormalizeIntensityd,
    ResizeWithPadOrCropd,
    ScaleIntensityRangePercentilesd,
)

import src.interpretability.config as _cfg
from .config import DATA_DIR, CSV_PATH, INPUT_SHAPE, N_SUBJECTS, DEVICE


# MONAI transforms  (selected at runtime based on config.NORM_TYPE)
_zscore_transforms = Compose([
    LoadImaged(keys=["image"]),
    EnsureChannelFirstd(keys=["image"]),
    ResizeWithPadOrCropd(keys=["image"], spatial_size=INPUT_SHAPE, mode="constant"),
    NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
])

_minmax_transforms = Compose([
    LoadImaged(keys=["image"]),
    EnsureChannelFirstd(keys=["image"]),
    ResizeWithPadOrCropd(keys=["image"], spatial_size=INPUT_SHAPE, mode="constant"),
    ScaleIntensityRangePercentilesd(
        keys=["image"], lower=0, upper=100,
        b_min=0.0, b_max=1.0, clip=True,
    ),
])


def get_val_transforms(norm_type: str = None):
    """Return the appropriate validation transforms for the active norm type."""
    if norm_type is None:
        norm_type = _cfg.NORM_TYPE
    if norm_type == "minmax":
        return _minmax_transforms
    return _zscore_transforms


# Keep a backward-compatible default (re-evaluated when accessed via function)
val_transforms = _zscore_transforms


# Dataset
class BrainAgeDataset(Dataset):
    """
    Yields (image_tensor, age, sex_binary, img_path) for each subject.

    The image tensor has shape (1, D, H, W) after MONAI transforms.
    """

    def __init__(self, df: pd.DataFrame, data_dir: str = DATA_DIR,
                 transform=None):
        self.df        = df.reset_index(drop=True)
        self.data_dir  = data_dir
        self.transform = transform if transform is not None else val_transforms

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row      = self.df.iloc[idx]
        filename = (
            f"{row['dataset']}_{row['subject_id']}_"
            f"{row['session_id']}_T1w.nii.gz"
        )
        img_path = os.path.join(self.data_dir, row["split"], filename)
        age      = torch.tensor(float(row["corrected_age_weeks"]), dtype=torch.float32)
        sex      = int(row["sex_binary"])
        data     = {"image": img_path}
        data     = self.transform(data)
        return data["image"], age, sex, img_path


# Helpers
def _pad_turesky(row: pd.Series) -> str:
    """Zero-pad Turesky subject IDs to 2 digits."""
    if row["dataset"] == "Turesky":
        return str(row["subject_id"]).zfill(2)
    return str(row["subject_id"])


def load_dataframe(csv_path: str = CSV_PATH) -> pd.DataFrame:
    """
    Read labels.csv and apply all type / ID-padding fixes.
    Returns a clean DataFrame with columns
    subject_id, session_id, corrected_age_weeks, sex_binary, split, dataset.
    """
    df = pd.read_csv(csv_path, dtype={"subject_id": str, "session_id": str})
    df["subject_id"]          = df.apply(_pad_turesky, axis=1)
    df["session_id"]          = df["session_id"].astype(str)
    df["corrected_age_weeks"] = df["corrected_age_weeks"].astype(float)
    df["sex_binary"]          = df["sex_binary"].astype(int)
    return df


def make_loaders(
    n_subjects: Optional[int] = N_SUBJECTS,
    data_dir:   str        = DATA_DIR,
    csv_path:   str        = CSV_PATH,
    num_workers: int       = 0,
):
    """
    Build and return:
        df_test      - test-split DataFrame
        test_ds      - BrainAgeDataset (test)
        test_loader  - DataLoader (test, batch_size=1)
        df_all       - all-splits DataFrame
        full_ds      - BrainAgeDataset (all splits)
        full_loader  - DataLoader (all splits, batch_size=1)
    """
    df_all = load_dataframe(csv_path)

    df_test = df_all[df_all["split"] == "test"].reset_index(drop=True)
    if n_subjects:
        df_test = df_test.iloc[:n_subjects]

    # Use the transforms matching the currently active normalization
    transforms = get_val_transforms()
    test_ds     = BrainAgeDataset(df_test, data_dir, transform=transforms)
    full_ds     = BrainAgeDataset(df_all,  data_dir, transform=transforms)

    test_loader = DataLoader(test_ds,  batch_size=1, shuffle=False, num_workers=num_workers)
    full_loader = DataLoader(full_ds,  batch_size=1, shuffle=False, num_workers=num_workers)

    print(f"Test subjects : {len(test_ds)}")
    print(f"All subjects  : {len(full_ds)}")

    return df_test, test_ds, test_loader, df_all, full_ds, full_loader
