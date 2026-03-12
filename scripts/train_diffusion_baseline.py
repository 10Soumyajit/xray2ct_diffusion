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
from src.models.diffusion_unet3d import (
    ConditionalDiffusionXrayToCTNet,
    DiffusionSchedule,
    ddim_sample,
    predict_x0_from_noise,
    q_sample,
)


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


class DiffusionCollate:
    def __init__(self, crop_size: int):
        self.crop_size = crop_size

    def __call__(self, items: List):
        batch = create_batch(items, as_torch=False)
        ct = batch["ct"]
        if self.crop_size > 0:
            cropped = [center_crop_3d(ct[i, 0], self.crop_size) for i in range(ct.shape[0])]
            max_shape = tuple(max(arr.shape[i] for arr in cropped) for i in range(3))
            padded = []
            for arr in cropped:
                pd = [(0, max_shape[i] - arr.shape[i]) for i in range(3)]
                padded.append(np.pad(arr, pd, mode="constant", constant_values=0))
            batch["ct"] = np.stack(padded, axis=0)[:, None, ...].astype(np.float32)
        return batch


def mae_metric(pred, target):
    return float((pred - target).abs().mean().item())


def psnr_metric(pred, target, max_value: float = 1.0):
    mse = float(((pred - target) ** 2).mean().item())
    mse = max(mse, 1e-12)
    return float(20.0 * np.log10(max_value) - 10.0 * np.log10(mse))


def _write_metric_row(csv_path: Path, row: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "train_eps_mse", "val_eps_mse", "val_mae", "val_psnr"],
        )
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def train(args: argparse.Namespace) -> None:
    try:
        import torch
        from torch.utils.data import DataLoader
    except Exception as exc:
        raise SystemExit(
            "Torch is required for training. Use a Python version supported by PyTorch (typically 3.10/3.11), then install torch."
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

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False,
        collate_fn=DiffusionCollate(args.patch_size),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
        collate_fn=DiffusionCollate(args.patch_size),
    ) if len(val_ds) > 0 else None

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = ConditionalDiffusionXrayToCTNet(cond_channels=2, base_channels=args.base_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    mse = torch.nn.MSELoss()

    schedule = DiffusionSchedule(args.timesteps, beta_start=args.beta_start, beta_end=args.beta_end, device=device)

    out_dir = ROOT / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = out_dir / "diffusion_metrics.csv"
    ckpt_last = out_dir / "diffusion_unet_last.pt"
    ckpt_best = out_dir / "diffusion_unet_best.pt"

    start_epoch = 1
    best_val_mae = float("inf")

    if args.resume and ckpt_last.exists():
        ckpt = torch.load(ckpt_last, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_mae = float(ckpt.get("best_val_mae", float("inf")))
        print(f"RESUME_FROM={ckpt_last} START_EPOCH={start_epoch}")

    def iterate_train(loader):
        model.train(True)
        total_loss = 0.0
        steps = 0
        for batch in loader:
            ct = torch.from_numpy(batch["ct"]).to(device)
            drr = torch.from_numpy(batch["drr"]).to(device)
            b = ct.shape[0]
            t = torch.randint(0, schedule.timesteps, (b,), device=device)
            noise = torch.randn_like(ct)
            x_t = q_sample(ct, t, noise, schedule)

            noise_pred = model(x_t, drr, t, (ct.shape[2], ct.shape[3], ct.shape[4]))
            loss = mse(noise_pred, noise)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            steps += 1

        return total_loss / max(steps, 1)

    @torch.no_grad()
    def iterate_val(loader):
        model.train(False)
        total_loss = 0.0
        total_mae = 0.0
        total_psnr = 0.0
        steps = 0
        for batch in loader:
            ct = torch.from_numpy(batch["ct"]).to(device)
            drr = torch.from_numpy(batch["drr"]).to(device)
            b = ct.shape[0]

            t = torch.randint(0, schedule.timesteps, (b,), device=device)
            noise = torch.randn_like(ct)
            x_t = q_sample(ct, t, noise, schedule)
            noise_pred = model(x_t, drr, t, (ct.shape[2], ct.shape[3], ct.shape[4]))
            loss = mse(noise_pred, noise)
            total_loss += float(loss.item())

            recon = ddim_sample(
                model,
                drr,
                (ct.shape[2], ct.shape[3], ct.shape[4]),
                schedule,
                sample_steps=args.val_sample_steps,
                clip_x0=True,
            )
            total_mae += mae_metric(recon, ct)
            total_psnr += psnr_metric(recon, ct)
            steps += 1

        denom = max(steps, 1)
        return total_loss / denom, total_mae / denom, total_psnr / denom

    for epoch in range(start_epoch, start_epoch + args.epochs):
        train_loss = iterate_train(train_loader)
        if val_loader is not None:
            val_loss, val_mae, val_psnr = iterate_val(val_loader)
        else:
            val_loss, val_mae, val_psnr = float("nan"), float("nan"), float("nan")

        print(
            f"EPOCH={epoch} TRAIN_EPS_MSE={train_loss:.6f} "
            f"VAL_EPS_MSE={val_loss:.6f} VAL_MAE={val_mae:.6f} VAL_PSNR={val_psnr:.3f}"
        )

        _write_metric_row(
            metrics_csv,
            {
                "epoch": epoch,
                "train_eps_mse": f"{train_loss:.8f}",
                "val_eps_mse": f"{val_loss:.8f}",
                "val_mae": f"{val_mae:.8f}",
                "val_psnr": f"{val_psnr:.8f}",
            },
        )

        payload = {
            "epoch": epoch,
            "best_val_mae": best_val_mae,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "args": vars(args),
        }
        torch.save(payload, ckpt_last)

        if not np.isnan(val_mae) and val_mae < best_val_mae:
            best_val_mae = val_mae
            payload["best_val_mae"] = best_val_mae
            torch.save(payload, ckpt_best)
            print(f"BEST_CHECKPOINT={ckpt_best} VAL_MAE={best_val_mae:.6f}")

    print(f"LAST_CHECKPOINT={ckpt_last}")
    print(f"METRICS_CSV={metrics_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train conditional diffusion Xray->CT baseline")
    parser.add_argument("--manifest", default="data/index/manifest.csv", help="Manifest CSV path")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=20, help="Max train samples for quick experiments")
    parser.add_argument("--val-limit", type=int, default=8, help="Max val samples for quick experiments")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Resume from artifacts/diffusion_unet_last.pt if present")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available")
    parser.add_argument("--timesteps", type=int, default=200)
    parser.add_argument("--beta-start", type=float, default=1e-4)
    parser.add_argument("--beta-end", type=float, default=2e-2)
    parser.add_argument("--val-sample-steps", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
