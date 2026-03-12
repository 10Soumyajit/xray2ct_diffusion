from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaselineXrayToCTNet(nn.Module):
    """A lightweight baseline that lifts 2D biplanar DRR features into a 3D CT volume."""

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
            nn.Conv3d(base_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, drr: torch.Tensor, target_shape_dhw: tuple[int, int, int]) -> torch.Tensor:
        """
        Args:
            drr: [B,2,H,W]
            target_shape_dhw: (D,H,W)
        Returns:
            ct_pred: [B,1,D,H,W] in [0,1]
        """
        depth, out_h, out_w = target_shape_dhw
        feat2d = self.encoder2d(drr)
        feat2d = F.interpolate(feat2d, size=(out_h, out_w), mode="bilinear", align_corners=False)
        feat3d = feat2d.unsqueeze(2).repeat(1, 1, depth, 1, 1)
        return self.decoder3d(feat3d)
