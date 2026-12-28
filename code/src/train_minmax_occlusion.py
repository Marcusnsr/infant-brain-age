"""
Train a brain-age model with:
  1. Min-max [0, 1] normalization  (instead of z-score)
  2. Random coarse-dropout occlusion augmentation

Run from repo root:
    python -m src.train_minmax_occlusion

The best checkpoint will be saved under:
    models/checkpoints_minmax_v<N>/
"""

import os, re, glob
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
from pytorch_lightning.callbacks import (
    ModelCheckpoint, EarlyStopping, LearningRateMonitor,
)
from pytorch_lightning.loggers import WandbLogger

from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd,
    RandAffined, RandFlipd, RandGaussianNoised,
    RandGibbsNoised, RandBiasFieldd,
    ResizeWithPadOrCropd, ScaleIntensityRangePercentilesd,
    RandCoarseDropoutd,
)

#  Paths & hyper-parameters
# Defaults to the code/ directory; set THESIS_BASE_DIR to use another location.
BASE_DIR     = os.environ.get(
    "THESIS_BASE_DIR",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
DATA_DIR     = os.path.join(BASE_DIR, "data_processed")
CSV_PATH     = os.path.join(BASE_DIR, "labels.csv")
INPUT_SHAPE  = (96, 96, 96)
BATCH_SIZE   = 4
LR           = 1e-4
WEIGHT_DECAY = 1e-2
MAX_EPOCHS   = 100


#  Dataset
class BrainAgeDataset(Dataset):
    def __init__(self, df, data_dir, transform):
        self.df, self.data_dir, self.transform = df, data_dir, transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        fn  = f"{row['dataset']}_{row['subject_id']}_{row['session_id']}_T1w.nii.gz"
        path = os.path.join(self.data_dir, row["split"], fn)
        age  = torch.tensor(float(row["corrected_age_weeks"]), dtype=torch.float32)
        data = self.transform({"image": path, "age": age})
        return data["image"], data["age"]


#  Min-max normalization transform
# ScaleIntensityRangePercentilesd with lower=0, upper=100 -> true min-max to [0,1]
_MINMAX_NORM = ScaleIntensityRangePercentilesd(
    keys=["image"], lower=0, upper=100,
    b_min=0.0, b_max=1.0, clip=True,
)


#  DataModule
class BrainDataModule(pl.LightningDataModule):
    def __init__(self):
        super().__init__()

    def setup(self, stage=None):
        df = pd.read_csv(CSV_PATH, dtype={"subject_id": str, "session_id": str})

        def _pad(row):
            return str(row["subject_id"]).zfill(2) if row["dataset"] == "Turesky" else str(row["subject_id"])

        df["subject_id"]          = df.apply(_pad, axis=1)
        df["session_id"]          = df["session_id"].astype(str)
        df["corrected_age_weeks"] = df["corrected_age_weeks"].astype(float)

        train_df = df[df["split"] == "train"]
        val_df   = df[df["split"] == "validation"]
        test_df  = df[df["split"] == "test"]
        print(f"Loaded: {len(train_df)} train, {len(val_df)} val, {len(test_df)} test")

        #  Train transforms (min-max + augmentation + occlusion)
        self.train_transforms = Compose([
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),

            # Geometric augmentation
            RandAffined(
                keys=["image"], prob=0.5,
                rotate_range=(0.17, 0.17, 0.17),
                scale_range=(0.1, 0.1, 0.1),
                mode="bilinear",
            ),
            RandFlipd(keys=["image"], prob=0.5, spatial_axis=0),

            # MRI-specific augmentation
            RandBiasFieldd(keys=["image"], prob=0.3),
            RandGaussianNoised(keys=["image"], prob=0.2, mean=0.0, std=0.1),
            RandGibbsNoised(keys=["image"], prob=0.1, alpha=(0.3, 0.7)),

            # Resize + min-max normalization
            ResizeWithPadOrCropd(keys=["image"], spatial_size=INPUT_SHAPE, mode="constant"),
            _MINMAX_NORM,

            # ★ Occlusion augmentation (random coarse dropout)
            # Drops 1-3 cubic patches of size ~12 voxels, filled with 0
            RandCoarseDropoutd(
                keys=["image"],
                holes=3,
                spatial_size=(12, 12, 12),
                fill_value=0.0,
                prob=0.3,
            ),
        ])

        #  Val / Test transforms (min-max only, no augmentation)
        self.val_transforms = Compose([
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            ResizeWithPadOrCropd(keys=["image"], spatial_size=INPUT_SHAPE, mode="constant"),
            _MINMAX_NORM,
        ])

        self.train_ds = BrainAgeDataset(train_df, DATA_DIR, self.train_transforms)
        self.val_ds   = BrainAgeDataset(val_df,   DATA_DIR, self.val_transforms)
        self.test_ds  = BrainAgeDataset(test_df,  DATA_DIR, self.val_transforms)

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=BATCH_SIZE, num_workers=0)

    def test_dataloader(self):
        return DataLoader(self.test_ds, batch_size=BATCH_SIZE, num_workers=0)


#  Model (identical architecture)
class Simple3DCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1, self.bn1, self.pool1 = nn.Conv3d(1,16,3,padding=1), nn.BatchNorm3d(16), nn.MaxPool3d(2)
        self.conv2, self.bn2, self.pool2 = nn.Conv3d(16,32,3,padding=1), nn.BatchNorm3d(32), nn.MaxPool3d(2)
        self.conv3, self.bn3, self.pool3 = nn.Conv3d(32,64,3,padding=1), nn.BatchNorm3d(64), nn.MaxPool3d(2)
        self.conv4, self.bn4, self.pool4 = nn.Conv3d(64,128,3,padding=1), nn.BatchNorm3d(128), nn.MaxPool3d(2)
        self.gap = nn.AdaptiveAvgPool3d(1)
        self.fc1, self.dropout, self.fc2 = nn.Linear(128,64), nn.Dropout(0.3), nn.Linear(64,1)

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))
        x = self.gap(x).view(x.size(0), -1)
        return self.fc2(self.dropout(F.relu(self.fc1(x))))


class BrainAgeSystem(pl.LightningModule):
    def __init__(self, lr=LR, weight_decay=WEIGHT_DECAY):
        super().__init__()
        self.save_hyperparameters()
        self.model   = Simple3DCNN()
        self.loss_fn = nn.L1Loss()

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, _):
        imgs, ages = batch
        loss = self.loss_fn(self(imgs).squeeze(1), ages)
        self.log("train_mae", loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, _):
        imgs, ages = batch
        loss = self.loss_fn(self(imgs).squeeze(1), ages)
        self.log("val_mae", loss, prog_bar=True, on_step=False, on_epoch=True)

    def test_step(self, batch, _):
        imgs, ages = batch
        self.log("test_mae", self.loss_fn(self(imgs).squeeze(1), ages))

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr,
                                weight_decay=self.hparams.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", factor=0.5, patience=5)
        return {"optimizer": opt,
                "lr_scheduler": {"scheduler": sched, "monitor": "val_mae",
                                 "interval": "epoch", "frequency": 1}}


#  Main
def main():
    # Auto-increment version
    nums = []
    for p in glob.glob(os.path.join(BASE_DIR, "models", "checkpoints_minmax_v*")):
        m = re.search(r"checkpoints_minmax_v(\d+)", p)
        if m:
            nums.append(int(m.group(1)))
    ver = max(nums) + 1 if nums else 1
    ckpt_dir = os.path.join(BASE_DIR, "models", f"checkpoints_minmax_v{ver}")
    run_name = f"minmax-occlusion-v{ver}"

    print(f"Checkpoint dir : {ckpt_dir}")
    print(f"Run name       : {run_name}")

    dm    = BrainDataModule()
    model = BrainAgeSystem()

    wandb_logger = WandbLogger(project="infant-brain-age", name=run_name)
    lr_monitor   = LearningRateMonitor(logging_interval="epoch")

    ckpt_cb = ModelCheckpoint(
        monitor="val_mae", dirpath=ckpt_dir,
        filename="minmax-{epoch:02d}-{val_mae:.2f}",
        save_top_k=1, mode="min",
    )
    early_cb = EarlyStopping(monitor="val_mae", patience=10, verbose=True, mode="min")

    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS,
        logger=wandb_logger,
        callbacks=[ckpt_cb, early_cb, lr_monitor],
        accelerator="auto", devices=1, log_every_n_steps=1,
    )

    trainer.fit(model, datamodule=dm)
    print(f"\nBest model: {ckpt_cb.best_model_path}")
    print(f"Best MAE  : {ckpt_cb.best_model_score:.2f}")

    # Test
    trainer.test(model, datamodule=dm, ckpt_path="best", weights_only=False)
    print(f"\n Training complete. Checkpoint -> {ckpt_dir}/")


if __name__ == "__main__":
    main()
