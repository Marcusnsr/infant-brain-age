"""
Shared helpers for loading BabySeg segmentations and resampling them
into the 96x96x96 model-input space.

Used by:
  - run_segmentation_attention.py
  - run_region_ablation.py
"""

import os
from typing import Optional
import numpy as np
import pandas as pd
import nibabel as nib
import nibabel.processing as nibproc

from .config import SEG_ROOT, INPUT_SHAPE


# Path resolution
def find_segmentation_path(row: pd.Series) -> Optional[str]:
    """
    Return the BabySeg segmentation path for *row*, or None if not found.

    Handles both BOBs and Turesky dataset naming conventions.
    """
    dataset    = row["dataset"]
    subject_id = str(row["subject_id"])
    session_id = str(row["session_id"])

    if dataset == "BOBs":
        seg_path = os.path.join(
            SEG_ROOT, "BOBS_seg",
            f"sub-{subject_id}",
            f"ses-{session_id.zfill(3)}",
            "babyseg", "babyseg_out.nii.gz",
        )
    else:   # Turesky
        seg_path = os.path.join(
            SEG_ROOT, "Turskey_seg",
            f"sub-{subject_id.zfill(2)}",
            f"ses-{session_id.zfill(2)}",
            "babyseg", "babyseg_out.nii.gz",
        )

    return seg_path if os.path.exists(seg_path) else None


# Spatial alignment
def center_crop_or_pad(
    vol:          np.ndarray,
    target_shape: tuple,
    fill:         int = 0,
) -> np.ndarray:
    """
    Replicate MONAI's ResizeWithPadOrCropd (centre crop, then centre pad)
    for a 3-D integer volume.
    """
    out = np.full(target_shape, fill, dtype=vol.dtype)
    slices_src, slices_dst = [], []
    for s_dim, t_dim in zip(vol.shape, target_shape):
        if s_dim >= t_dim:
            start_s = (s_dim - t_dim) // 2
            slices_src.append(slice(start_s, start_s + t_dim))
            slices_dst.append(slice(0, t_dim))
        else:
            start_d = (t_dim - s_dim) // 2
            slices_src.append(slice(0, s_dim))
            slices_dst.append(slice(start_d, start_d + s_dim))
    out[tuple(slices_dst)] = vol[tuple(slices_src)]
    return out


def load_segmentation_in_model_space(
    row:               pd.Series,
    processed_t1_path: str,
    target_shape:      tuple = INPUT_SHAPE,
) -> Optional[np.ndarray]:
    """
    Load BabySeg segmentation and resample into the voxel grid of the
    *already-processed* T1w scan, then centre-crop/pad to *target_shape*.

    Returns
    int32 array of shape *target_shape* with region label IDs, or None
    if no segmentation file was found.
    """
    seg_path = find_segmentation_path(row)
    if seg_path is None:
        return None

    seg_img       = nib.load(seg_path)
    t1_img        = nib.load(processed_t1_path)
    seg_resampled = nibproc.resample_from_to(
        seg_img, t1_img, order=0, mode="constant", cval=0
    )
    seg_np = np.round(seg_resampled.get_fdata()).astype(np.int32)
    return center_crop_or_pad(seg_np, target_shape, fill=0)
