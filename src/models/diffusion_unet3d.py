from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 2e-2) -> torch.Tensor:
    if timesteps < 2:
        raise ValueError("timesteps must be >= 2")
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)


class DiffusionSchedule:
    def __init__(self, timesteps: int, beta_start: float = 1e-4, beta_end: float = 2e-2, device: torch.device | None = None):
        self.timesteps = timesteps
        self.betas = build_linear_beta_schedule(timesteps, beta_start=beta_start, beta_end=beta_end)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        if device is not None:
            self.to(device)

    def to(self, device: torch.device) -> "DiffusionSchedule":
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        self.sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.to(device)
        self.sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod.to(device)
        return self


def _extract(coeff: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
    out = coeff.gather(0, t)
    return out.reshape((x_shape[0],) + (1,) * (len(x_shape) - 1))


def q_sample(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor, schedule: DiffusionSchedule) -> torch.Tensor:
    sqrt_alpha_bar = _extract(schedule.sqrt_alphas_cumprod, t, x0.shape)
    sqrt_one_minus = _extract(schedule.sqrt_one_minus_alphas_cumprod, t, x0.shape)
    return sqrt_alpha_bar * x0 + sqrt_one_minus * noise


def predict_x0_from_noise(x_t: torch.Tensor, t: torch.Tensor, noise_pred: torch.Tensor, schedule: DiffusionSchedule) -> torch.Tensor:
    sqrt_alpha_bar = _extract(schedule.sqrt_alphas_cumprod, t, x_t.shape)
    sqrt_one_minus = _extract(schedule.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
    x0 = (x_t - sqrt_one_minus * noise_pred) / torch.clamp(sqrt_alpha_bar, min=1e-8)
    return x0


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    device = t.device
    if half == 0:
        return torch.zeros((t.shape[0], dim), device=device, dtype=torch.float32)
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half - 1, 1))
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros((emb.shape[0], 1), device=device, dtype=emb.dtype)], dim=1)
    return emb


class ConditionalDiffusionXrayToCTNet(nn.Module):
    """Lightweight conditional denoiser for 2D biplanar DRR -> 3D CT diffusion."""

    def __init__(self, cond_channels: int = 2, base_channels: int = 16, time_embed_dim: int = 64):
        super().__init__()
        self.cond_encoder2d = nn.Sequential(
            nn.Conv2d(cond_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, base_channels),
            nn.ReLU(inplace=True),
            nn.Linear(base_channels, base_channels),
        )

        self.in_block = nn.Sequential(
            nn.Conv3d(1 + base_channels, base_channels * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_channels * 2, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.out_head = nn.Conv3d(base_channels, 1, kernel_size=1)
        self.time_embed_dim = time_embed_dim

    def forward(self, x_t: torch.Tensor, drr: torch.Tensor, t: torch.Tensor, target_shape_dhw: tuple[int, int, int]) -> torch.Tensor:
        depth, out_h, out_w = target_shape_dhw

        cond2d = self.cond_encoder2d(drr)
        cond2d = F.interpolate(cond2d, size=(out_h, out_w), mode="bilinear", align_corners=False)
        cond3d = cond2d.unsqueeze(2).repeat(1, 1, depth, 1, 1)

        h = torch.cat([x_t, cond3d], dim=1)
        h = self.in_block(h)

        t_emb = timestep_embedding(t, self.time_embed_dim)
        t_feat = self.time_mlp(t_emb).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        h = h + t_feat
        h = F.relu(h, inplace=True)

        return self.out_head(h)


@torch.no_grad()
def ddim_sample(
    model: nn.Module,
    drr: torch.Tensor,
    shape_dhw: tuple[int, int, int],
    schedule: DiffusionSchedule,
    sample_steps: int,
    clip_x0: bool = True,
) -> torch.Tensor:
    b = drr.shape[0]
    depth, height, width = shape_dhw
    device = drr.device

    x_t = torch.randn((b, 1, depth, height, width), device=device)
    steps = max(2, min(sample_steps, schedule.timesteps))
    time_seq = torch.linspace(schedule.timesteps - 1, 0, steps, device=device).long()

    for i in range(len(time_seq) - 1):
        t = time_seq[i].repeat(b)
        t_next = time_seq[i + 1]

        noise_pred = model(x_t, drr, t, shape_dhw)
        x0 = predict_x0_from_noise(x_t, t, noise_pred, schedule)
        if clip_x0:
            x0 = x0.clamp(0.0, 1.0)

        alpha_bar_next = schedule.alphas_cumprod[t_next]
        sqrt_alpha_bar_next = torch.sqrt(alpha_bar_next)
        sqrt_one_minus_next = torch.sqrt(1.0 - alpha_bar_next)
        x_t = sqrt_alpha_bar_next * x0 + sqrt_one_minus_next * noise_pred

    t_last = time_seq[-1].repeat(b)
    noise_pred = model(x_t, drr, t_last, shape_dhw)
    x0 = predict_x0_from_noise(x_t, t_last, noise_pred, schedule)
    return x0.clamp(0.0, 1.0) if clip_x0 else x0
