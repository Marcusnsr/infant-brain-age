"""
Central configuration for all interpretability analyses.
Edit the paths and hyperparameters here; every other module imports from here.
"""

import os
import torch
import matplotlib.pyplot as plt

# Paths
# Repo "Code" directory (two levels up from this file). Override with the
# THESIS_BASE_DIR environment variable to run from a different location.
BASE_DIR   = os.environ.get(
    "THESIS_BASE_DIR",
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
)

DATA_DIR   = os.path.join(BASE_DIR, "data_processed")
CSV_PATH   = os.path.join(BASE_DIR, "labels.csv")
SEG_ROOT   = os.path.join(BASE_DIR, "datasets", "raw_segmentations")

# Multi-model configuration
# Each entry: key -> { name, model_path, norm_type, output_subdir }
#   norm_type: "zscore" (original z-score) or "minmax" (0-1 min-max)
#
# ACTIVE_CONFIGS controls which configs to run. Default = both.
# Set to e.g. ["zscore"] or ["minmax"] to run only one.
MODEL_CONFIGS = {
    "zscore": {
        "name":          "Z-Score Normalization (Original)",
        "model_path":    os.path.join(BASE_DIR, "models",
                                      "checkpoints_baseline_v2",
                                      "baseline-epoch=39-val_mae=3.52.ckpt"),
        "norm_type":     "zscore",
        "output_subdir": "zscore_norm",
    },
    "minmax": {
        "name":          "Min-Max [0,1] + Occlusion Augmentation",
        "model_path":    os.path.join(BASE_DIR, "models",
                                      "checkpoints_minmax_v1",
                                      "minmax-epoch=38-val_mae=4.21.ckpt"),
        "norm_type":     "minmax",
        "output_subdir": "minmax_norm",
    },
}

ACTIVE_CONFIGS = list(MODEL_CONFIGS.keys())   # default: run both

#  Runtime state (updated by set_active_config)
_OUTPUT_BASE = os.path.join(BASE_DIR, "interpretability_outputs")
MODEL_PATH   = MODEL_CONFIGS["zscore"]["model_path"]       # initial default
OUTPUT_DIR   = os.path.join(_OUTPUT_BASE, "zscore_norm")    # initial default
NORM_TYPE    = "zscore"                                     # initial default


def set_active_config(config_key: str):
    """
    Switch the runtime state to a specific model configuration.
    Updates MODEL_PATH, OUTPUT_DIR, and NORM_TYPE at module level.
    Call this at the top of each script's per-config loop.
    """
    import src.interpretability.config as _cfg
    cfg = MODEL_CONFIGS[config_key]
    _cfg.MODEL_PATH = cfg["model_path"]
    _cfg.OUTPUT_DIR = os.path.join(_cfg._OUTPUT_BASE, cfg["output_subdir"])
    _cfg.NORM_TYPE  = cfg["norm_type"]
    print(f"\n{'='*60}")
    print(f"  Active config : {config_key} - {cfg['name']}")
    print(f"  Model path    : {_cfg.MODEL_PATH}")
    print(f"  Output dir    : {_cfg.OUTPUT_DIR}")
    print(f"  Norm type     : {_cfg.NORM_TYPE}")
    print(f"{'='*60}\n")

# Model / data
INPUT_SHAPE = (96, 96, 96)   # (D, H, W) after MONAI crop/pad

# Number of test subjects to analyse (None = all)
N_SUBJECTS = None

# Interpretability method hyperparameters

# SmoothGrad
SMOOTHGRAD_N     = 25
SMOOTHGRAD_NOISE = 0.10

# Occlusion sensitivity
OCCLUSION_PATCH  = 12   # side length of the cubic occluding patch (voxels)
OCCLUSION_STRIDE = 8    # stride between patch positions

# LIME
LIME_N_SAMPLES     = 200   # random perturbations
LIME_N_SUPERVOXELS = 100   # target number of supervoxels
LIME_COMPACTNESS   = 0.01  # SLIC compactness

# Analysis settings

# Age-bucket analysis
N_AGE_BUCKETS = 4   # quartile split

# Faithfulness evaluation
FAITH_STEPS = 20    # number of % steps (5 %, 10 %, ..., 100 %)

# Sanity-check subjects (fewer is fine; 5-10 is usually sufficient)
SANITY_N_SUBJECTS = 6
SANITY_SG_N       = 15   # SmoothGrad samples (fewer for speed)
SANITY_SG_NOISE   = 0.10

# Segmentation-attention thresholds
THRESHOLD_PCTS    = [5, 10, 15, 20]
PRIMARY_THRESHOLD = 10   # main threshold (top-10% of brain voxels)

# Region ablation & segmentation-attention fill configurations
#   fill value is computed PER SUBJECT at runtime:
#     "zero" -> 0.0  (background / black)
#     "max"  -> img.max()  (brightest signal in that image)
#     "mean" -> mean of non-zero (brain) voxels in that image
FILL_CONFIGS = [
    ("fill_0",    "Fill = 0 (Background/Black)"),
    ("fill_max",  "Fill = Max Intensity (White)"),
    ("fill_mean", "Fill = Brain Mean Intensity"),
]

OCCLUDE_VAL    = 0.0   # legacy default (used outside 3-config loop)
TOP_N_SCATTER  = 6     # top-N regions for per-region scatter plots

# Age-bin analysis (quartile-based; computed at runtime from test-set ages)
AGE_BIN_N = 4          # number of quartile-based age bins

# Device
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# Method registry  (key -> display name, colormap)
METHOD_KEYS = ["vanilla", "smoothgrad", "gradcam", "occlusion", "lime"]

METHOD_NAMES = {
    "vanilla":    "Vanilla Gradient",
    "smoothgrad": "SmoothGrad",
    "gradcam":    "Grad-CAM",
    "occlusion":  "Occlusion Sensitivity",
    "lime":       "LIME",
}

METHOD_CMAPS = {
    "vanilla":    "hot",
    "smoothgrad": "inferno",
    "gradcam":    "jet",
    "occlusion":  "RdYlBu_r",
    "lime":       "YlOrRd",
}

# BabySeg label dictionary (FreeSurfer-style neonatal labels)
REGION_LABELS = {
    0:   "Background",
    2:   "L White Matter",
    3:   "L Cortex",
    4:   "L Lat. Ventricle",
    8:   "L Cerebellum",
    10:  "L Thalamus",
    11:  "L Caudate",
    16:  "Brainstem",
    17:  "L Hippocampus",
    18:  "L Amygdala",
    28:  "L VentralDC",
    41:  "R White Matter",
    42:  "R Cortex",
    43:  "R Lat. Ventricle",
    47:  "R Cerebellum",
    49:  "R Thalamus",
    50:  "R Caudate",
    53:  "R Hippocampus",
    54:  "R Amygdala",
    60:  "R VentralDC",
    169: "Corpus Callosum",
    176: "4th Ventricle",
}

BRAIN_LABEL_IDS = [lid for lid in REGION_LABELS if lid != 0]

# Distinct colour per region (TABLEAU first, then CSS4 overflow)
import matplotlib.colors as mcolors
_base_colours  = list(mcolors.TABLEAU_COLORS.values()) + list(mcolors.CSS4_COLORS.values())
REGION_COLOURS = {
    lid: _base_colours[i % len(_base_colours)]
    for i, lid in enumerate(BRAIN_LABEL_IDS)
}

# Fixed marker per region - ensures consistent shapes across ALL scatter plots.
# We cycle through a pool of distinguishable markers; every region always gets
# the same marker regardless of its importance rank or which plot it appears in.
_MARKER_POOL = ["o", "s", "^", "D", "v", "P", "*", "X", "h", "p",
                "<", ">", "d", "H", "8"]
REGION_MARKERS = {
    lid: _MARKER_POOL[i % len(_MARKER_POOL)]
    for i, lid in enumerate(BRAIN_LABEL_IDS)
}

# Output sub-directory structure
MAIN_SUBDIRS = [
    "individual/vanilla",
    "individual/smoothgrad",
    "individual/gradcam",
    "individual/occlusion",
    "individual/lime",
    "group/vanilla",
    "group/smoothgrad",
    "group/gradcam",
    "group/occlusion",
    "group/lime",
    "age_buckets",
    "gender",
    "differences",
    "faithfulness",
]

# Global matplotlib style  (applied once on import)
plt.rcParams.update({
    "font.size":          12,
    "axes.titlesize":     14,
    "axes.labelsize":     13,
    "xtick.labelsize":    11,
    "ytick.labelsize":    11,
    "legend.fontsize":    11,
    "figure.titlesize":   16,
    "figure.dpi":        100,
    "savefig.dpi":       150,
    "savefig.bbox":      "tight",
    "axes.grid":          True,
    "grid.linestyle":    "--",
    "grid.alpha":         0.4,
})
