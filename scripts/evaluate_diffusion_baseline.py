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
from src.metrics.reconstruction import PROFILE_DEFAULTS, TissueThresholds, get_thresholds, ssim_3d_global, threshold_dice_metrics
from src.models.diffusion_unet3d import ConditionalDiffusionXrayToCTNet, DiffusionSchedule, ddim_sample


def center_crop_3d(volume: np.ndarray, crop_size: int) -> np.ndarray:
    d, h, w = volume.shape
    cd = min(crop_size, d)
    ch = min(crop_size, h)
    cw = min(crop_size, w)
    sd = (d - cd) // 2
    sh = (h - ch) // 2
    sw = (w - cw) // 2
    return volume[sd:sd + cd, sh:sh + ch, sw:sw + cw]


class EvalDiffusionCollate:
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


def l1_metric(pred, target) -> float:
    return float((pred - target).abs().mean().item())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate diffusion checkpoint on split")
    parser.add_argument("--manifest", default="data/index/manifest.csv")
    parser.add_argument("--checkpoint", default="artifacts/diffusion_unet_best.pt")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--timesteps", type=int, default=None, help="Override diffusion timesteps")
    parser.add_argument("--beta-start", type=float, default=None)
    parser.add_argument("--beta-end", type=float, default=None)
    parser.add_argument("--sample-steps", type=int, default=30)
    parser.add_argument("--summary-csv", default="artifacts/test_diffusion_metrics.csv")
    parser.add_argument("--per-case-csv", default="artifacts/test_diffusion_metrics_per_case.csv")
    parser.add_argument("--threshold-profile", default="diffusion", choices=sorted(PROFILE_DEFAULTS.keys()))
    parser.add_argument("--lung-low", type=float, default=None)
    parser.add_argument("--lung-high", type=float, default=None)
    parser.add_argument("--liver-low", type=float, default=None)
    parser.add_argument("--liver-high", type=float, default=None)
    parser.add_argument("--bone-low", type=float, default=None)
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
        pin_memory=False,
        collate_fn=EvalDiffusionCollate(args.patch_size),
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    try:
        ckpt = torch.load(ROOT / args.checkpoint, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(ROOT / args.checkpoint, map_location=device)
    except Exception:
        ckpt = torch.load(ROOT / args.checkpoint, map_location=device)
    ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}

    base_channels = int(ckpt_args.get("base_channels", 16))
    timesteps = int(args.timesteps if args.timesteps is not None else ckpt_args.get("timesteps", 200))
    beta_start = float(args.beta_start if args.beta_start is not None else ckpt_args.get("beta_start", 1e-4))
    beta_end = float(args.beta_end if args.beta_end is not None else ckpt_args.get("beta_end", 2e-2))

    model = ConditionalDiffusionXrayToCTNet(cond_channels=2, base_channels=base_channels).to(device)
    model.load_state_dict(ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt)
    model.eval()

    schedule = DiffusionSchedule(timesteps, beta_start=beta_start, beta_end=beta_end, device=device)

    rows = []
    base_thr = get_thresholds(args.threshold_profile)
    thresholds = TissueThresholds(
        lung_low=float(args.lung_low if args.lung_low is not None else base_thr.lung_low),
        lung_high=float(args.lung_high if args.lung_high is not None else base_thr.lung_high),
        liver_low=float(args.liver_low if args.liver_low is not None else base_thr.liver_low),
        liver_high=float(args.liver_high if args.liver_high is not None else base_thr.liver_high),
        bone_low=float(args.bone_low if args.bone_low is not None else base_thr.bone_low),
    )
    with torch.no_grad():
        for batch in loader:
            ct = torch.from_numpy(batch["ct"]).to(device)
            drr = torch.from_numpy(batch["drr"]).to(device)
            pred = ddim_sample(
                model,
                drr,
                (ct.shape[2], ct.shape[3], ct.shape[4]),
                schedule,
                sample_steps=args.sample_steps,
                clip_x0=True,
            )

            for i, case_id in enumerate(batch["case_id"]):
                p = pred[i:i + 1]
                t = ct[i:i + 1]
                rows.append(
                    {
                        "case_id": case_id,
                        "split": args.split,
                        "l1": l1_metric(p, t),
                        "mae": mae_metric(p, t),
                        "psnr": psnr_metric(p, t),
                        "ssim": ssim_3d_global(p, t),
                        **threshold_dice_metrics(p, t, thresholds=thresholds),
                    }
                )

    out_per_case = ROOT / args.per_case_csv
    out_per_case.parent.mkdir(parents=True, exist_ok=True)
    with out_per_case.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "case_id",
                "split",
                "l1",
                "mae",
                "psnr",
                "ssim",
                "dice_lung_proxy",
                "dice_liver_proxy",
                "dice_bone_proxy",
            ],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "case_id": r["case_id"],
                    "split": r["split"],
                    "l1": f"{r['l1']:.8f}",
                    "mae": f"{r['mae']:.8f}",
                    "psnr": f"{r['psnr']:.8f}",
                    "ssim": f"{r['ssim']:.8f}",
                    "dice_lung_proxy": f"{r['dice_lung_proxy']:.8f}",
                    "dice_liver_proxy": f"{r['dice_liver_proxy']:.8f}",
                    "dice_bone_proxy": f"{r['dice_bone_proxy']:.8f}",
                }
            )

    mean_l1 = float(np.mean([r["l1"] for r in rows]))
    mean_mae = float(np.mean([r["mae"] for r in rows]))
    mean_psnr = float(np.mean([r["psnr"] for r in rows]))
    mean_ssim = float(np.mean([r["ssim"] for r in rows]))
    mean_dice_lung_proxy = float(np.mean([r["dice_lung_proxy"] for r in rows]))
    mean_dice_liver_proxy = float(np.mean([r["dice_liver_proxy"] for r in rows]))
    mean_dice_bone_proxy = float(np.mean([r["dice_bone_proxy"] for r in rows]))

    out_summary = ROOT / args.summary_csv
    with out_summary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "n_cases",
                "mean_l1",
                "mean_mae",
                "mean_psnr",
                "mean_ssim",
                "mean_dice_lung_proxy",
                "mean_dice_liver_proxy",
                "mean_dice_bone_proxy",
                "checkpoint",
                "sample_steps",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "split": args.split,
                "n_cases": len(rows),
                "mean_l1": f"{mean_l1:.8f}",
                "mean_mae": f"{mean_mae:.8f}",
                "mean_psnr": f"{mean_psnr:.8f}",
                "mean_ssim": f"{mean_ssim:.8f}",
                "mean_dice_lung_proxy": f"{mean_dice_lung_proxy:.8f}",
                "mean_dice_liver_proxy": f"{mean_dice_liver_proxy:.8f}",
                "mean_dice_bone_proxy": f"{mean_dice_bone_proxy:.8f}",
                "checkpoint": args.checkpoint,
                "sample_steps": args.sample_steps,
            }
        )

    print(f"EVAL_SPLIT={args.split}")
    print(f"N_CASES={len(rows)}")
    print(f"MEAN_L1={mean_l1:.6f}")
    print(f"MEAN_MAE={mean_mae:.6f}")
    print(f"MEAN_PSNR={mean_psnr:.6f}")
    print(f"MEAN_SSIM={mean_ssim:.6f}")
    print(f"MEAN_DICE_LUNG_PROXY={mean_dice_lung_proxy:.6f}")
    print(f"MEAN_DICE_LIVER_PROXY={mean_dice_liver_proxy:.6f}")
    print(f"MEAN_DICE_BONE_PROXY={mean_dice_bone_proxy:.6f}")
    print(f"SUMMARY_CSV={out_summary}")
    print(f"PER_CASE_CSV={out_per_case}")


if __name__ == "__main__":
    main()
