# Infant brain age from MRI

**Can a small neural network tell how old an infant's brain looks from an MRI scan?**

Code for my MSc thesis in Computer Science at the University of Copenhagen, *Predicting Infant Brain Age from Structural
MRI: Developing a Normative Baseline for Detecting Atypical Developmental Trajectories in Early Infancy* (2026).

Advisors: Melanie Ganz-Benjaminsen and Madeleine Kate Wyburd.

[![Conference poster](docs/poster.png)](docs/poster.pdf)

*Poster presented at the FIT'NG Annual Conference 2026. [Open the PDF](docs/poster.pdf).*

## Overview

The gap between how old a brain looks and how old the child is could become an early marker for developmental problems such
as cerebral palsy. Most brain-age models need large datasets and a lot of compute, which rarely exist for infants. This
project builds a small model for the first year of life, and then looks closely at what it has learned.

## Results

| Model | Test error (MAE) |
|---|---|
| **3D CNN, about 299,000 parameters** | **3.82 weeks** (R² = 0.80) |
| Brain volume baseline (linear) | 5.46 weeks |

- **Data:** 134 scans of healthy infants from two public datasets, split into 91 train, 19 validation and 24 test scans.
- **What the model looks at:** five attribution methods point to the central and periventricular white matter, where
  myelination changes the image the most.
- **How that changes with age:** removing brain regions one at a time shows that the cortex matters most early on, and white
  matter takes over later in the first year.
- **Limits:** the model did not transfer directly to a clinical cohort scanned with a different protocol. Differences
  between scanners are the main obstacle to using it in practice.

## Repository

```
code/
  src/
    preprocessing.ipynb           reorient, resample to 1 mm, crop to 96x96x96
    training_main.ipynb           model development and final training
    train_minmax_occlusion.py     training script for the min-max variant
    TBV_analysis.ipynb            brain volume baseline
    intensity_histograms.py       comparison of image intensities between datasets
    interpretability/             attribution maps, sanity checks and region ablation
  models/                         trained checkpoints
  create_*.py, regenerate_*.py    figure scripts
  labels.example.csv              format of the labels file
docs/                             conference poster
```

## Running it

```bash
conda create -n brain-age python=3.10 && conda activate brain-age
cd code
pip install -r requirements.txt
```

No MRI data is included. To use your own:

1. Put the scans in `code/data_processed/{train,validation,test}/`, named `{dataset}_{subject}_{session}_T1w.nii.gz`.
2. Add `code/labels.csv` with the same columns as `labels.example.csv`.

```bash
python -m src.train_minmax_occlusion                         # train
python -m src.interpretability.run_interpretability          # attribution maps
python -m src.interpretability.run_sanity_checks
python -m src.interpretability.run_region_ablation           # needs BabySeg segmentations
```

Paths, checkpoints and analysis settings are in `code/src/interpretability/config.py`. Set `THESIS_BASE_DIR` if your data is
stored somewhere else.

## The model

Four blocks of 3D convolution, batch normalisation, ReLU and max pooling, followed by global average pooling and two fully
connected layers with dropout. The input is one T1-weighted volume of 96 x 96 x 96 voxels and the output is an age in weeks.

## Data

- **BOBs** (Baby Open Brains): Feczko et al., *Scientific Data*, 2025.
- **Turesky et al.**: OpenNeuro, 2021.

The clinical data used in the thesis is not public, so it is not part of this repository.

## License

MIT, see [LICENSE](LICENSE).
