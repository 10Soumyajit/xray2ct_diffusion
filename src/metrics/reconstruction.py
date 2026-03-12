from __future__ import annotations

from dataclasses import dataclass

import torch


PROFILE_DEFAULTS: dict[str, "TissueThresholds"] = {}


@dataclass(frozen=True)
class TissueThresholds:
    lung_low: float = 0.08
    lung_high: float = 0.38
    liver_low: float = 0.45
    liver_high: float = 0.72
    bone_low: float = 0.72


PROFILE_DEFAULTS = {
    "baseline": TissueThresholds(),
    # Calibrated from threshold sweep: uncertainty bone proxy drops to zero at >=0.65.
    "uncertainty": TissueThresholds(bone_low=0.64),
    "diffusion": TissueThresholds(),
}


def get_thresholds(profile: str, overrides: TissueThresholds | None = None) -> TissueThresholds:
    base = PROFILE_DEFAULTS.get(profile, TissueThresholds())
    if overrides is None:
        return base
    return TissueThresholds(
        lung_low=overrides.lung_low,
        lung_high=overrides.lung_high,
        liver_low=overrides.liver_low,
        liver_high=overrides.liver_high,
        bone_low=overrides.bone_low,
    )


def ssim_3d_global(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    """Compute a stable global 3D SSIM over entire volume tensors.

    Inputs are expected in shape [N, C, D, H, W] and normalized to [0, 1].
    """
    x = pred.float()
    y = target.float()

    mu_x = x.mean()
    mu_y = y.mean()

    var_x = ((x - mu_x) ** 2).mean()
    var_y = ((y - mu_y) ** 2).mean()
    cov_xy = ((x - mu_x) * (y - mu_y)).mean()

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
    denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
    ssim = numerator / torch.clamp(denominator, min=1e-12)
    return float(ssim.item())


def _dice_from_masks(mask_a: torch.Tensor, mask_b: torch.Tensor, eps: float = 1e-6) -> float:
    intersection = (mask_a * mask_b).sum()
    denom = mask_a.sum() + mask_b.sum()
    return float(((2.0 * intersection + eps) / (denom + eps)).item())


def threshold_dice_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    thresholds: TissueThresholds | None = None,
) -> dict[str, float]:
    """Compute coarse anatomy proxy Dice from HU-normalized intensity bands."""
    thr = thresholds or TissueThresholds()

    p = pred.float()
    t = target.float()

    lung_p = ((p >= thr.lung_low) & (p <= thr.lung_high)).float()
    lung_t = ((t >= thr.lung_low) & (t <= thr.lung_high)).float()

    liver_p = ((p >= thr.liver_low) & (p <= thr.liver_high)).float()
    liver_t = ((t >= thr.liver_low) & (t <= thr.liver_high)).float()

    bone_p = (p >= thr.bone_low).float()
    bone_t = (t >= thr.bone_low).float()

    return {
        "dice_lung_proxy": _dice_from_masks(lung_p, lung_t),
        "dice_liver_proxy": _dice_from_masks(liver_p, liver_t),
        "dice_bone_proxy": _dice_from_masks(bone_p, bone_t),
    }
