from __future__ import annotations

import argparse
import csv
from pathlib import Path
import random
import sys
from typing import List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataio.dataset import XRayCTDataset, create_batch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def center_crop_3d(volume: np.ndarray, crop_size: int) -> np.ndarray:
    d, h, w = volume.shape
    cd = min(crop_size, d)
    ch = min(crop_size, h)
    cw = min(crop_size, w)

    sd = (d - cd) // 2
    sh = (h - ch) // 2
    sw = (w - cw) // 2
    return volume[sd:sd + cd, sh:sh + ch, sw:sw + cw]


class UncertaintyCollate:
    def __init__(self, crop_size: int):
        self.crop_size = crop_size

    def __call__(self, items: List):
        batch = create_batch(items, as_torch=False)
        ct = batch["ct"]
        if self.crop_size > 0:
            cropped = []
            for idx in range(ct.shape[0]):
                cropped.append(center_crop_3d(ct[idx, 0], self.crop_size))
            max_shape = tuple(max(arr.shape[i] for arr in cropped) for i in range(3))
            padded = []
            for arr in cropped:
                pd = [(0, max_shape[i] - arr.shape[i]) for i in range(3)]
                padded.append(np.pad(arr, pd, mode="constant", constant_values=0))
            ct = np.stack(padded, axis=0)[:, None, ...].astype(np.float32)
            batch["ct"] = ct
        return batch


def mae_metric(pred, target):
    return float((pred - target).abs().mean().item())


def psnr_metric(pred, target, max_value: float = 1.0):
    mse = float(((pred - target) ** 2).mean().item())
    mse = max(mse, 1e-12)
    return float(20.0 * np.log10(max_value) - 10.0 * np.log10(mse))


def gaussian_nll(mean, logvar, target, clamp_min: float, clamp_max: float):
    bounded_logvar = logvar.clamp(min=clamp_min, max=clamp_max)
    precision = (-bounded_logvar).exp()
    sq_error = (target - mean) ** 2
    return 0.5 * (precision * sq_error + bounded_logvar).mean(), bounded_logvar


def ssim_loss_3d(pred, target, data_range: float = 1.0):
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
    ssim = numerator / denominator.clamp(min=1e-12)
    return 1.0 - ssim


def gradient_consistency_loss(pred, target):
    pz = pred[:, :, 1:, :, :] - pred[:, :, :-1, :, :]
    py = pred[:, :, :, 1:, :] - pred[:, :, :, :-1, :]
    px = pred[:, :, :, :, 1:] - pred[:, :, :, :, :-1]

    tz = target[:, :, 1:, :, :] - target[:, :, :-1, :, :]
    ty = target[:, :, :, 1:, :] - target[:, :, :, :-1, :]
    tx = target[:, :, :, :, 1:] - target[:, :, :, :, :-1]

    return (pz - tz).abs().mean() + (py - ty).abs().mean() + (px - tx).abs().mean()


def _is_better(current: float, best: float, metric: str) -> bool:
    if np.isnan(current):
        return False
    if metric in {"mae", "nll", "loss"}:
        return current < best
    if metric == "psnr":
        return current > best
    return False


def _phase_weights(epoch: int, args: argparse.Namespace) -> tuple[float, float, float, str]:
    if epoch <= args.warmup_epochs:
        return (
            float(args.nll_weight_warmup),
            float(args.l1_weight_warmup),
            float(args.sigma_reg_weight_warmup),
            "warmup",
        )
    return (
        float(args.nll_weight),
        float(args.l1_weight),
        float(args.sigma_reg_weight),
        "finetune",
    )


def _write_metric_row(csv_path: Path, row: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_nll",
                "train_loss",
                "train_mae",
                "val_nll",
                "val_loss",
                "val_mae",
                "val_psnr",
                "val_mean_sigma",
                "train_ssim_loss",
                "train_grad_loss",
                "val_ssim_loss",
                "val_grad_loss",
            ],
        )
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _init_metrics_csv(csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_nll",
                "train_loss",
                "train_mae",
                "val_nll",
                "val_loss",
                "val_mae",
                "val_psnr",
                "val_mean_sigma",
                "train_ssim_loss",
                "train_grad_loss",
                "val_ssim_loss",
                "val_grad_loss",
            ],
        )
        writer.writeheader()


def train(args: argparse.Namespace) -> None:
    try:
        import torch
        from torch.utils.data import DataLoader
        from src.models.uncertainty_unet3d import build_uncertainty_model
    except Exception as exc:
        raise SystemExit(
            "Torch is required for training. On this setup, use a Python version supported by PyTorch (typically 3.10/3.11), then install torch."
        ) from exc

    set_seed(args.seed)

    train_ds = XRayCTDataset(
        root=ROOT,
        manifest_csv=ROOT / args.manifest,
        split="train",
        limit=args.limit,
        shuffle=True,
        seed=args.seed,
    )
    val_ds = XRayCTDataset(
        root=ROOT,
        manifest_csv=ROOT / args.manifest,
        split="val",
        limit=max(1, min(args.val_limit, len(train_ds))) if args.val_limit else None,
        shuffle=False,
    )

    if len(train_ds) == 0:
        raise SystemExit("No training samples found.")

    collate_fn = UncertaintyCollate(args.patch_size)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
        collate_fn=collate_fn,
    ) if len(val_ds) > 0 else None

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = build_uncertainty_model(
        model_variant=args.model_variant,
        in_channels=2,
        base_channels=args.base_channels,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    metrics_csv = ROOT / args.metrics_csv
    ckpt_last = ROOT / args.ckpt_last
    ckpt_best = ROOT / args.ckpt_best
    ckpt_last.parent.mkdir(parents=True, exist_ok=True)
    ckpt_best.parent.mkdir(parents=True, exist_ok=True)

    start_epoch = 1
    if args.best_metric == "psnr":
        best_metric_value = float("-inf")
    else:
        best_metric_value = float("inf")

    if args.resume and ckpt_last.exists():
        ckpt = torch.load(ckpt_last, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_metric_value = float(
            ckpt.get(
                "best_metric_value",
                ckpt.get("best_val_nll", float("inf") if args.best_metric != "psnr" else float("-inf")),
            )
        )
        print(f"RESUME_FROM={ckpt_last} START_EPOCH={start_epoch}")
    else:
        _init_metrics_csv(metrics_csv)

    def iterate_loader(
        loader,
        train_mode: bool,
        nll_weight: float,
        l1_weight: float,
        sigma_reg_weight: float,
        ssim_weight: float,
        grad_weight: float,
    ):
        model.train(train_mode)
        total_nll = 0.0
        total_loss = 0.0
        total_mae = 0.0
        total_psnr = 0.0
        total_sigma = 0.0
        total_ssim_loss = 0.0
        total_grad_loss = 0.0
        steps = 0

        for batch in loader:
            ct = torch.from_numpy(batch["ct"]).to(device)
            drr = torch.from_numpy(batch["drr"]).to(device)
            geometry = torch.from_numpy(batch["geometry"]).to(device)

            target_shape = (ct.shape[2], ct.shape[3], ct.shape[4])

            with torch.set_grad_enabled(train_mode):
                mean, logvar = model(drr, target_shape, geometry=geometry)
                nll, bounded_logvar = gaussian_nll(
                    mean,
                    logvar,
                    ct,
                    clamp_min=args.logvar_min,
                    clamp_max=args.logvar_max,
                )

                recon_l1 = torch.abs(mean - ct).mean()
                recon_ssim = ssim_loss_3d(mean, ct)
                recon_grad = gradient_consistency_loss(mean, ct)
                sigma = torch.exp(0.5 * bounded_logvar)
                sigma_mean = sigma.mean()
                loss = (
                    nll_weight * nll
                    + l1_weight * recon_l1
                    + ssim_weight * recon_ssim
                    + grad_weight * recon_grad
                    + sigma_reg_weight * sigma_mean
                )

                if train_mode:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()

            total_nll += float(nll.item())
            total_loss += float(loss.item())
            total_mae += mae_metric(mean.detach(), ct)
            total_psnr += psnr_metric(mean.detach(), ct)
            total_sigma += float(sigma.mean().item())
            total_ssim_loss += float(recon_ssim.detach().item())
            total_grad_loss += float(recon_grad.detach().item())
            steps += 1

        denom = max(steps, 1)
        return (
            total_nll / denom,
            total_loss / denom,
            total_mae / denom,
            total_psnr / denom,
            total_sigma / denom,
            total_ssim_loss / denom,
            total_grad_loss / denom,
        )

    for epoch in range(start_epoch, start_epoch + args.epochs):
        nll_w, l1_w, sigma_w, phase_name = _phase_weights(epoch, args)
        train_nll, train_loss, train_mae, train_psnr, train_sigma, train_ssim_loss, train_grad_loss = iterate_loader(
            train_loader,
            train_mode=True,
            nll_weight=nll_w,
            l1_weight=l1_w,
            sigma_reg_weight=sigma_w,
            ssim_weight=args.ssim_weight,
            grad_weight=args.grad_weight,
        )

        if val_loader is not None:
            val_nll, val_loss, val_mae, val_psnr, val_sigma, val_ssim_loss, val_grad_loss = iterate_loader(
                val_loader,
                train_mode=False,
                nll_weight=nll_w,
                l1_weight=l1_w,
                sigma_reg_weight=sigma_w,
                ssim_weight=args.ssim_weight,
                grad_weight=args.grad_weight,
            )
        else:
            val_nll, val_loss, val_mae, val_psnr, val_sigma, val_ssim_loss, val_grad_loss = (
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
            )

        print(
            f"EPOCH={epoch} PHASE={phase_name} W_NLL={nll_w:.3f} W_L1={l1_w:.3f} W_SIGMA={sigma_w:.3f} "
            f"TRAIN_NLL={train_nll:.6f} TRAIN_LOSS={train_loss:.6f} TRAIN_MAE={train_mae:.6f} TRAIN_PSNR={train_psnr:.3f} "
            f"TRAIN_SIGMA={train_sigma:.6f} TRAIN_SSIM_LOSS={train_ssim_loss:.6f} TRAIN_GRAD_LOSS={train_grad_loss:.6f} "
            f"VAL_NLL={val_nll:.6f} VAL_LOSS={val_loss:.6f} VAL_MAE={val_mae:.6f} "
            f"VAL_PSNR={val_psnr:.3f} VAL_SIGMA={val_sigma:.6f} VAL_SSIM_LOSS={val_ssim_loss:.6f} VAL_GRAD_LOSS={val_grad_loss:.6f}"
        )

        _write_metric_row(
            metrics_csv,
            {
                "epoch": epoch,
                "train_nll": f"{train_nll:.8f}",
                "train_loss": f"{train_loss:.8f}",
                "train_mae": f"{train_mae:.8f}",
                "val_nll": f"{val_nll:.8f}",
                "val_loss": f"{val_loss:.8f}",
                "val_mae": f"{val_mae:.8f}",
                "val_psnr": f"{val_psnr:.8f}",
                "val_mean_sigma": f"{val_sigma:.8f}",
                "train_ssim_loss": f"{train_ssim_loss:.8f}",
                "train_grad_loss": f"{train_grad_loss:.8f}",
                "val_ssim_loss": f"{val_ssim_loss:.8f}",
                "val_grad_loss": f"{val_grad_loss:.8f}",
            },
        )

        if args.best_metric == "mae":
            candidate_metric = val_mae
        elif args.best_metric == "psnr":
            candidate_metric = val_psnr
        elif args.best_metric == "loss":
            candidate_metric = val_loss
        else:
            candidate_metric = val_nll

        payload = {
            "epoch": epoch,
            "best_metric_name": args.best_metric,
            "best_metric_value": best_metric_value,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "args": vars(args),
        }
        torch.save(payload, ckpt_last)

        if _is_better(candidate_metric, best_metric_value, args.best_metric):
            best_metric_value = candidate_metric
            payload["best_metric_value"] = best_metric_value
            torch.save(payload, ckpt_best)
            print(f"BEST_CHECKPOINT={ckpt_best} {args.best_metric.upper()}={best_metric_value:.6f}")

    print(f"LAST_CHECKPOINT={ckpt_last}")
    print(f"METRICS_CSV={metrics_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train uncertainty-aware Xray->CT baseline")
    parser.add_argument("--manifest", default="data/index/manifest.csv", help="Manifest CSV path")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--model-variant", default="v3", choices=["v1", "v2", "v3"])
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=20, help="Max train samples for quick experiments")
    parser.add_argument("--val-limit", type=int, default=8, help="Max val samples for quick experiments")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Resume from artifacts/uncertainty_unet_last.pt if present")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available")
    parser.add_argument("--logvar-min", type=float, default=-6.0)
    parser.add_argument("--logvar-max", type=float, default=2.0)
    parser.add_argument("--nll-weight", type=float, default=0.2, help="Weight for Gaussian NLL term")
    parser.add_argument("--l1-weight", type=float, default=0.5, help="Weight for mean reconstruction L1 term")
    parser.add_argument("--sigma-reg-weight", type=float, default=0.01, help="Weight for sigma magnitude regularization")
    parser.add_argument("--ssim-weight", type=float, default=0.2, help="Weight for structural SSIM loss term")
    parser.add_argument("--grad-weight", type=float, default=0.15, help="Weight for gradient consistency loss term")
    parser.add_argument("--warmup-epochs", type=int, default=5, help="Number of warmup epochs before finetune phase")
    parser.add_argument("--nll-weight-warmup", type=float, default=0.0)
    parser.add_argument("--l1-weight-warmup", type=float, default=1.0)
    parser.add_argument("--sigma-reg-weight-warmup", type=float, default=0.0)
    parser.add_argument("--best-metric", default="mae", choices=["mae", "psnr", "nll", "loss"])
    parser.add_argument("--metrics-csv", default="artifacts/uncertainty_metrics.csv")
    parser.add_argument("--ckpt-last", default="artifacts/uncertainty_unet_last.pt")
    parser.add_argument("--ckpt-best", default="artifacts/uncertainty_unet_best.pt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
