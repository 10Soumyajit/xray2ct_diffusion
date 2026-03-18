from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataio.dataset import XRayCTDataset, create_batch
from src.metrics.reconstruction import ssim_3d_global
from src.models.baseline_unet3d import BaselineXrayToCTNet
from src.models.uncertainty_unet3d import build_uncertainty_model


def center_crop_3d(volume: np.ndarray, crop_size: int) -> np.ndarray:
    d, h, w = volume.shape
    cd = min(crop_size, d)
    ch = min(crop_size, h)
    cw = min(crop_size, w)
    sd = (d - cd) // 2
    sh = (h - ch) // 2
    sw = (w - cw) // 2
    return volume[sd:sd + cd, sh:sh + ch, sw:sw + cw]


class EvalCollate:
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


def mae_metric(pred, target) -> float:
    return float((pred - target).abs().mean().item())


def psnr_metric(pred, target, max_value: float = 1.0) -> float:
    mse = float(((pred - target) ** 2).mean().item())
    mse = max(mse, 1e-12)
    return float(20.0 * np.log10(max_value) - 10.0 * np.log10(mse))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate blend of baseline and uncertainty predictions")
    parser.add_argument("--manifest", default="data/real_paired/index/manifest_real_paired.csv")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--baseline-checkpoint", default="artifacts/baseline_unet_best.pt")
    parser.add_argument("--uncertainty-checkpoint", default="artifacts/uncertainty_unet_v2_real_best.pt")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--alpha-start", type=float, default=0.0)
    parser.add_argument("--alpha-end", type=float, default=1.0)
    parser.add_argument("--alpha-step", type=float, default=0.1)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--summary-csv", default="artifacts/real_test_blend_baseline_uncertainty.csv")
    return parser.parse_args()


def main() -> None:
    import torch
    from torch.utils.data import DataLoader

    args = parse_args()

    ds = XRayCTDataset(
        root=ROOT,
        manifest_csv=ROOT / args.manifest,
        split=args.split,
        limit=args.limit,
        shuffle=False,
    )
    if len(ds) == 0:
        raise SystemExit(f"No samples found in split={args.split}")

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=EvalCollate(args.patch_size),
        pin_memory=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    baseline = BaselineXrayToCTNet(in_channels=2, base_channels=16).to(device)
    b_ckpt = torch.load(ROOT / args.baseline_checkpoint, map_location=device)
    baseline.load_state_dict(b_ckpt["model_state"] if isinstance(b_ckpt, dict) and "model_state" in b_ckpt else b_ckpt)
    baseline.eval()

    u_ckpt = torch.load(ROOT / args.uncertainty_checkpoint, map_location=device)
    u_args = u_ckpt.get("args", {}) if isinstance(u_ckpt, dict) else {}
    variant = u_args.get("model_variant", "v2")
    base_channels = int(u_args.get("base_channels", 16))
    uncertainty = build_uncertainty_model(model_variant=variant, in_channels=2, base_channels=base_channels).to(device)
    uncertainty.load_state_dict(u_ckpt["model_state"] if isinstance(u_ckpt, dict) and "model_state" in u_ckpt else u_ckpt)
    uncertainty.eval()

    alphas = []
    a = args.alpha_start
    while a <= args.alpha_end + 1e-9:
        alphas.append(round(a, 6))
        a += args.alpha_step

    rows = []

    with torch.no_grad():
        for alpha in alphas:
            mae_vals = []
            psnr_vals = []
            ssim_vals = []

            for batch in loader:
                ct = torch.from_numpy(batch["ct"]).to(device)
                drr = torch.from_numpy(batch["drr"]).to(device)

                pred_b = baseline(drr, (ct.shape[2], ct.shape[3], ct.shape[4]))
                pred_u, _ = uncertainty(drr, (ct.shape[2], ct.shape[3], ct.shape[4]))
                pred = (1.0 - alpha) * pred_b + alpha * pred_u

                mae_vals.append(mae_metric(pred, ct))
                psnr_vals.append(psnr_metric(pred, ct))
                ssim_vals.append(ssim_3d_global(pred, ct))

            rows.append(
                {
                    "alpha_uncertainty": f"{alpha:.4f}",
                    "mean_mae": f"{float(np.mean(mae_vals)):.8f}",
                    "mean_psnr": f"{float(np.mean(psnr_vals)):.8f}",
                    "mean_ssim": f"{float(np.mean(ssim_vals)):.8f}",
                    "n_cases": str(len(mae_vals)),
                }
            )

    out = ROOT / args.summary_csv
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["alpha_uncertainty", "mean_mae", "mean_psnr", "mean_ssim", "n_cases"])
        writer.writeheader()
        writer.writerows(rows)

    best_mae = sorted(rows, key=lambda r: float(r["mean_mae"]))[0]
    best_psnr = sorted(rows, key=lambda r: float(r["mean_psnr"]), reverse=True)[0]
    best_ssim = sorted(rows, key=lambda r: float(r["mean_ssim"]), reverse=True)[0]

    print(f"OUT_CSV={out}")
    print("BEST_BY_MAE=" + str(best_mae))
    print("BEST_BY_PSNR=" + str(best_psnr))
    print("BEST_BY_SSIM=" + str(best_ssim))


if __name__ == "__main__":
    main()
