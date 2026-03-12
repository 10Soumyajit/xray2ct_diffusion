from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProbabilisticXrayToCTNet(nn.Module):
    """Baseline-style model that predicts CT mean and log-variance volumes."""

    def __init__(self, in_channels: int = 2, base_channels: int = 16):
        super().__init__()
        self.encoder2d = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.decoder3d = nn.Sequential(
            nn.Conv3d(base_channels, base_channels * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_channels * 2, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.mean_head = nn.Sequential(
            nn.Conv3d(base_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.logvar_head = nn.Conv3d(base_channels, 1, kernel_size=1)

    def forward(self, drr: torch.Tensor, target_shape_dhw: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            drr: [B,2,H,W]
            target_shape_dhw: (D,H,W)
        Returns:
            mean: [B,1,D,H,W] in [0,1]
            logvar: [B,1,D,H,W]
        """
        depth, out_h, out_w = target_shape_dhw
        feat2d = self.encoder2d(drr)
        feat2d = F.interpolate(feat2d, size=(out_h, out_w), mode="bilinear", align_corners=False)
        feat3d = feat2d.unsqueeze(2).repeat(1, 1, depth, 1, 1)
        feat3d = self.decoder3d(feat3d)
        mean = self.mean_head(feat3d)
        logvar = self.logvar_head(feat3d)
        return mean, logvar


class _ResBlock3D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.conv1(x))
        y = self.conv2(y)
        return self.act(x + y)


class ProbabilisticXrayToCTNetV2(nn.Module):
    """Improved uncertainty model with deeper 2D encoder and depth-aware 3D refinement."""

    def __init__(self, in_channels: int = 2, base_channels: int = 16):
        super().__init__()

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c3, c3, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.reduce = nn.Conv2d(c1 + c2 + c3, c3, kernel_size=1)
        self.stem3d = nn.Sequential(
            nn.Conv3d(c3 + 1, c3, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.refine3d = nn.Sequential(
            _ResBlock3D(c3),
            _ResBlock3D(c3),
            nn.Conv3d(c3, c2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            _ResBlock3D(c2),
            nn.Conv3d(c2, c1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.mean_head = nn.Sequential(
            nn.Conv3d(c1, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.logvar_head = nn.Conv3d(c1, 1, kernel_size=1)

    def forward(self, drr: torch.Tensor, target_shape_dhw: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        depth, out_h, out_w = target_shape_dhw

        f1 = self.enc1(drr)
        f2 = self.enc2(f1)
        f3 = self.enc3(f2)

        f2_up = F.interpolate(f2, size=(out_h, out_w), mode="bilinear", align_corners=False)
        f3_up = F.interpolate(f3, size=(out_h, out_w), mode="bilinear", align_corners=False)
        f1_up = F.interpolate(f1, size=(out_h, out_w), mode="bilinear", align_corners=False)

        fused2d = self.reduce(torch.cat([f1_up, f2_up, f3_up], dim=1))
        feat3d = fused2d.unsqueeze(2).repeat(1, 1, depth, 1, 1)

        z_coord = torch.linspace(-1.0, 1.0, steps=depth, device=drr.device, dtype=drr.dtype)
        z_coord = z_coord.view(1, 1, depth, 1, 1).expand(drr.shape[0], 1, depth, out_h, out_w)
        feat3d = torch.cat([feat3d, z_coord], dim=1)

        feat3d = self.stem3d(feat3d)
        feat3d = self.refine3d(feat3d)

        mean = self.mean_head(feat3d)
        logvar = self.logvar_head(feat3d)
        return mean, logvar


def build_uncertainty_model(model_variant: str, in_channels: int, base_channels: int) -> nn.Module:
    variant = (model_variant or "v1").lower()
    if variant == "v2":
        return ProbabilisticXrayToCTNetV2(in_channels=in_channels, base_channels=base_channels)
    return ProbabilisticXrayToCTNet(in_channels=in_channels, base_channels=base_channels)
