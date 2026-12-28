"""
All five interpretability / saliency methods, defined once and shared
by every analysis script.

Methods
1. vanilla_gradient       - ∂output/∂input (absolute gradient magnitude)
2. smoothgrad             - Average |gradient| over N noisy copies of input
3. GradCAM3D              - 3-D Grad-CAM (hooks into a target conv layer)
4. occlusion_sensitivity_3d - Patch-occlude and record prediction change
5. lime_3d                - LIME with 3-D SLIC supervoxels + Ridge regression
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from scipy.ndimage import zoom
from sklearn.linear_model import Ridge
from skimage.segmentation import slic

from .config import (
    DEVICE, INPUT_SHAPE,
    SMOOTHGRAD_N, SMOOTHGRAD_NOISE,
    OCCLUSION_PATCH, OCCLUSION_STRIDE,
    LIME_N_SAMPLES, LIME_N_SUPERVOXELS, LIME_COMPACTNESS,
    METHOD_KEYS, METHOD_NAMES, METHOD_CMAPS,
)
from .model import Simple3DCNN


# 1. Vanilla Gradient
def vanilla_gradient(model: nn.Module, img_tensor: torch.Tensor) -> np.ndarray:
    """
    Compute ∂output/∂input and return the absolute gradient magnitude per voxel.

    Parameters
    model      : nn.Module in eval mode
    img_tensor : (1, 1, D, H, W) tensor

    Returns
    ndarray of shape (D, H, W)
    """
    model.eval()
    x = img_tensor.clone().detach().to(DEVICE).requires_grad_(True)
    output = model(x)
    model.zero_grad()
    output.backward()
    return x.grad.data.abs().squeeze().cpu().numpy()


# 2. SmoothGrad
def smoothgrad(
    model:       nn.Module,
    img_tensor:  torch.Tensor,
    n_samples:   int   = SMOOTHGRAD_N,
    noise_level: float = SMOOTHGRAD_NOISE,
) -> np.ndarray:
    """
    Average |gradient| over *n_samples* noisy copies of the input.
    Reduces high-frequency gradient noise (Smilkov et al., 2017).

    Returns ndarray of shape (D, H, W).
    """
    model.eval()
    img   = img_tensor.clone().detach().to(DEVICE)
    sigma = noise_level * (img.max() - img.min()).item()
    accum = torch.zeros_like(img.squeeze())

    for _ in range(n_samples):
        noisy = img + torch.randn_like(img) * sigma
        noisy.requires_grad_(True)
        out = model(noisy)
        model.zero_grad()
        out.backward()
        accum += noisy.grad.data.abs().squeeze()

    return (accum / n_samples).cpu().numpy()


# 3. Grad-CAM (3-D)
class GradCAM3D:
    """
    3-D Grad-CAM (Selvaraju et al., 2017).

    Registers forward / backward hooks on *target_layer* to capture
    feature-map activations and their gradients.

    Usage
    gc = GradCAM3D(model, model.conv4)
    cam = gc(img_tensor, target_size=INPUT_SHAPE)
    gc.remove_hooks()
    """

    def __init__(self, model: Simple3DCNN, target_layer: nn.Module):
        self.model        = model
        self.target_layer = target_layer
        self._activations = None
        self._gradients   = None
        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self._activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self._gradients = grad_out[0].detach()

    def __call__(
        self,
        img_tensor:  torch.Tensor,
        target_size: Optional[tuple] = None,
    ) -> np.ndarray:
        self.model.eval()
        x = img_tensor.clone().detach().to(DEVICE).requires_grad_(True)
        output = self.model(x)
        self.model.zero_grad()
        output.backward()

        acts    = self._activations[0]                          # (C, d, h, w)
        grads   = self._gradients[0]                            # (C, d, h, w)
        weights = grads.mean(dim=(-3, -2, -1), keepdim=True)   # (C, 1, 1, 1)
        cam     = F.relu((weights * acts).sum(dim=0)).cpu().numpy()

        if target_size is None:
            target_size = INPUT_SHAPE
        D, H, W = target_size
        zoom_f  = (D / cam.shape[0], H / cam.shape[1], W / cam.shape[2])
        cam     = zoom(cam, zoom_f, order=1)
        cam     = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    def remove_hooks(self):
        self._fwd_hook.remove()
        self._bwd_hook.remove()

    # Alias used in sanity_checks
    def remove(self):
        self.remove_hooks()


# 4. Occlusion Sensitivity (3-D)
def occlusion_sensitivity_3d(
    model:         nn.Module,
    img_tensor:    torch.Tensor,
    patch_size:    int   = OCCLUSION_PATCH,
    stride:        int   = OCCLUSION_STRIDE,
    occlude_value: float = 0.0,
) -> np.ndarray:
    """
    Slide a zero-filled 3-D cubic patch over the volume and record the
    absolute change in prediction at each position.

    Model-agnostic.  Runtime ∝ (D/stride)³ forward passes per subject.
    Overlapping patch contributions are averaged.

    Returns ndarray of shape (D, H, W).
    """
    model.eval()
    img     = img_tensor.clone().detach().to(DEVICE)
    D, H, W = img.shape[-3:]

    with torch.no_grad():
        baseline = model(img).item()

    sensitivity = np.zeros((D, H, W), dtype=np.float32)
    counts      = np.zeros((D, H, W), dtype=np.float32)

    for d in range(0, D - patch_size + 1, stride):
        for h in range(0, H - patch_size + 1, stride):
            for w in range(0, W - patch_size + 1, stride):
                occ = img.clone()
                occ[0, 0, d:d+patch_size, h:h+patch_size, w:w+patch_size] = occlude_value
                with torch.no_grad():
                    diff = abs(model(occ).item() - baseline)
                sensitivity[d:d+patch_size, h:h+patch_size, w:w+patch_size] += diff
                counts     [d:d+patch_size, h:h+patch_size, w:w+patch_size] += 1

    return sensitivity / np.maximum(counts, 1)


# 5. LIME (3-D supervoxel-based)
def lime_3d(
    model:         nn.Module,
    img_tensor:    torch.Tensor,
    n_samples:     int   = LIME_N_SAMPLES,
    n_supervoxels: int   = LIME_N_SUPERVOXELS,
    compactness:   float = LIME_COMPACTNESS,
) -> np.ndarray:
    """
    LIME-style explanation for a 3-D CNN (Ribeiro et al., 2016).

    Steps
    1. Segment the volume into supervoxels (SLIC).
    2. Sample random binary on/off masks over supervoxels.
    3. Run the model on each masked input (off -> set to 0).
    4. Fit a distance-weighted Ridge regression: mask -> predicted age.
    5. Map |coefficient| back to voxel space.

    Returns normalised attribution ndarray of shape (D, H, W).
    """
    model.eval()
    img_np = img_tensor.squeeze().cpu().numpy()

    segments = slic(
        img_np, n_segments=n_supervoxels,
        compactness=compactness, sigma=1,
        channel_axis=None, start_label=0,
    )
    seg_ids = np.unique(segments)
    n_segs  = len(seg_ids)

    masks = np.random.randint(0, 2, size=(n_samples, n_segs)).astype(np.float32)
    preds = np.zeros(n_samples, dtype=np.float32)

    for i, mask_row in enumerate(masks):
        perturbed = img_np.copy()
        for seg_idx, seg_id in enumerate(seg_ids):
            if mask_row[seg_idx] == 0:
                perturbed[segments == seg_id] = 0.0
        perturbed_t = (
            torch.tensor(perturbed, dtype=torch.float32)
            .unsqueeze(0).unsqueeze(0).to(DEVICE)
        )
        with torch.no_grad():
            preds[i] = model(perturbed_t).item()

    ones         = np.ones(n_segs, dtype=np.float32)
    dists        = np.sqrt(((masks - ones) ** 2).sum(axis=1))
    kernel_width = 0.25 * np.sqrt(n_segs)
    weights      = np.exp(-(dists ** 2) / (2 * kernel_width ** 2))

    reg = Ridge(alpha=1.0, fit_intercept=True)
    reg.fit(masks, preds, sample_weight=weights)
    coefs = np.abs(reg.coef_)

    attribution = np.zeros_like(img_np, dtype=np.float32)
    for seg_idx, seg_id in enumerate(seg_ids):
        attribution[segments == seg_id] = coefs[seg_idx]

    amax = attribution.max()
    if amax > 0:
        attribution /= amax
    return attribution


# Convenience: compute all 5 maps for one image
def compute_all_maps(
    model:      nn.Module,
    img_tensor: torch.Tensor,
    sg_n:       int   = SMOOTHGRAD_N,
    sg_noise:   float = SMOOTHGRAD_NOISE,
) -> dict:
    """
    Compute all five saliency maps for *img_tensor*.

    Returns dict {method_key: ndarray(D,H,W)}.
    """
    gc = GradCAM3D(model, model.conv4)
    maps = {
        "vanilla":    vanilla_gradient(model, img_tensor),
        "smoothgrad": smoothgrad(model, img_tensor, n_samples=sg_n, noise_level=sg_noise),
        "gradcam":    gc(img_tensor, target_size=INPUT_SHAPE),
        "occlusion":  occlusion_sensitivity_3d(model, img_tensor),
        "lime":       lime_3d(model, img_tensor),
    }
    gc.remove_hooks()
    return maps


def build_methods_dict(vanilla, smoothgrad_m, gradcam, occlusion, lime) -> dict:
    """
    Return an ordered dict:
        method_key -> (maps_list, cmap_str, display_title)

    Used by group / age-bucket / gender analyses.
    """
    return {
        "vanilla":    (vanilla,       METHOD_CMAPS["vanilla"],    METHOD_NAMES["vanilla"]),
        "smoothgrad": (smoothgrad_m,  METHOD_CMAPS["smoothgrad"], METHOD_NAMES["smoothgrad"]),
        "gradcam":    (gradcam,       METHOD_CMAPS["gradcam"],    METHOD_NAMES["gradcam"]),
        "occlusion":  (occlusion,     METHOD_CMAPS["occlusion"],  METHOD_NAMES["occlusion"]),
        "lime":       (lime,          METHOD_CMAPS["lime"],       METHOD_NAMES["lime"]),
    }
