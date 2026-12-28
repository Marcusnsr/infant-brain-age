"""
Shared model architecture (Simple3DCNN + BrainAgeSystem LightningModule).
Imported by all analysis scripts so the definition lives in one place.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from .config import MODEL_PATH, DEVICE


class Simple3DCNN(nn.Module):
    """4-layer 3-D convolutional network for brain-age regression."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv3d(1,  16,  kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm3d(16)
        self.pool1 = nn.MaxPool3d(2)

        self.conv2 = nn.Conv3d(16, 32,  kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm3d(32)
        self.pool2 = nn.MaxPool3d(2)

        self.conv3 = nn.Conv3d(32, 64,  kernel_size=3, padding=1)
        self.bn3   = nn.BatchNorm3d(64)
        self.pool3 = nn.MaxPool3d(2)

        self.conv4 = nn.Conv3d(64, 128, kernel_size=3, padding=1)
        self.bn4   = nn.BatchNorm3d(128)
        self.pool4 = nn.MaxPool3d(2)

        self.gap     = nn.AdaptiveAvgPool3d(1)
        self.fc1     = nn.Linear(128, 64)
        self.dropout = nn.Dropout(p=0.3)
        self.fc2     = nn.Linear(64, 1)

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


class BrainAgeSystem(pl.LightningModule):
    """PyTorch Lightning wrapper for training / loading checkpoints."""

    def __init__(self, lr: float = 1e-4, weight_decay: float = 1e-2):
        super().__init__()
        self.save_hyperparameters()
        self.model   = Simple3DCNN()
        self.loss_fn = nn.L1Loss()

    def forward(self, x):
        return self.model(x)


def load_model(model_path: str = MODEL_PATH, device=None):
    """
    Load a BrainAgeSystem checkpoint, move to *device*, and return
    both the Lightning wrapper and the inner Simple3DCNN.

    Parameters
    model_path : str
    device     : torch.device (defaults to config.DEVICE)

    Returns
    brain_age_system : BrainAgeSystem (eval mode)
    model            : Simple3DCNN   (eval mode, on device)
    """
    if device is None:
        device = DEVICE

    system = BrainAgeSystem.load_from_checkpoint(model_path, weights_only=False)
    system.eval()
    system.to(device)
    print(
        f"Model loaded from {model_path}\n"
        f"  Parameters : {sum(p.numel() for p in system.parameters()):,}\n"
        f"  Device     : {device}"
    )
    return system, system.model
