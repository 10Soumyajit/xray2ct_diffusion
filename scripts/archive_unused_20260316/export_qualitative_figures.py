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

from src.models.baseline_unet3d import BaselineXrayToCTNet
from src.models.diffusion_unet3d import ConditionalDiffusionXrayToCTNet, DiffusionSchedule, ddim_sample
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


def read_manifest_rows(path: Path, split: str) -> List[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if (r.get("split") or "").strip() == split]
    rows.sort(key=lambda r: (r.get("case_id") or ""))
    return rows


def to_abs(rel_path: str) -> Path:
    return ROOT / rel_path.replace("\\", "/")


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def psnr(a: np.ndarray, b: np.ndarray, max_value: float = 1.0) -> float:
    mse = float(np.mean((a - b) ** 2))
    mse = max(mse, 1e-12)
    return float(20.0 * np.log10(max_value) - 10.0 * np.log10(mse))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export qualitative multi-model test figures")
    parser.add_argument("--manifest", default="data/index/manifest.csv")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--num-cases", type=int, default=10)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--baseline-ckpt", default="artifacts/baseline_unet_best.pt")
    parser.add_argument("--uncertainty-ckpt", default="artifacts/uncertainty_unet_best.pt")
    parser.add_argument("--diffusion-ckpt", default="artifacts/diffusion_unet_best.pt")
    parser.add_argument("--diffusion-sample-steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out-dir", default="artifacts/qualitative_test10")
    parser.add_argument("--metrics-csv", default="artifacts/qualitative_test10/qualitative_metrics.csv")
    return parser.parse_args()


def main() -> None:
    import matplotlib.pyplot as plt
    import torch

    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    rows = read_manifest_rows(ROOT / args.manifest, split=args.split)
    if not rows:
        raise SystemExit(f"No rows found for split={args.split}")
    rows = rows[: max(1, args.num_cases)]

    baseline = BaselineXrayToCTNet(in_channels=2, base_channels=16).to(device)
    uncertainty = None

    ckpt_b = torch.load(ROOT / args.baseline_ckpt, map_location=device)
    try:
        ckpt_u = torch.load(ROOT / args.uncertainty_ckpt, map_location=device, weights_only=True)
    except TypeError:
        ckpt_u = torch.load(ROOT / args.uncertainty_ckpt, map_location=device)
    except Exception:
        ckpt_u = torch.load(ROOT / args.uncertainty_ckpt, map_location=device)

    ckpt_u_args = ckpt_u.get("args", {}) if isinstance(ckpt_u, dict) else {}
    u_variant = ckpt_u_args.get("model_variant", "v1")
    u_base_channels = int(ckpt_u_args.get("base_channels", 16))
    uncertainty = build_uncertainty_model(model_variant=u_variant, in_channels=2, base_channels=u_base_channels).to(device)

    baseline.load_state_dict(ckpt_b["model_state"] if isinstance(ckpt_b, dict) and "model_state" in ckpt_b else ckpt_b)
    uncertainty.load_state_dict(ckpt_u["model_state"] if isinstance(ckpt_u, dict) and "model_state" in ckpt_u else ckpt_u)

    try:
        ckpt_d = torch.load(ROOT / args.diffusion_ckpt, map_location=device, weights_only=True)
    except TypeError:
        ckpt_d = torch.load(ROOT / args.diffusion_ckpt, map_location=device)
    except Exception:
        ckpt_d = torch.load(ROOT / args.diffusion_ckpt, map_location=device)
    ckpt_d_args = ckpt_d.get("args", {}) if isinstance(ckpt_d, dict) else {}
    d_base_channels = int(ckpt_d_args.get("base_channels", 16))
    d_timesteps = int(ckpt_d_args.get("timesteps", 200))
    d_beta_start = float(ckpt_d_args.get("beta_start", 1e-4))
    d_beta_end = float(ckpt_d_args.get("beta_end", 2e-2))

    diffusion = ConditionalDiffusionXrayToCTNet(cond_channels=2, base_channels=d_base_channels).to(device)
    diffusion.load_state_dict(ckpt_d["model_state"] if isinstance(ckpt_d, dict) and "model_state" in ckpt_d else ckpt_d)
    schedule = DiffusionSchedule(d_timesteps, beta_start=d_beta_start, beta_end=d_beta_end, device=device)

    baseline.eval()
    uncertainty.eval()
    diffusion.eval()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_rows: list[dict[str, str | float]] = []

    with torch.no_grad():
        for idx, row in enumerate(rows):
            case_id = (row.get("case_id") or "").strip()
            ct = np.load(to_abs((row.get("ct_path") or "").strip())).astype(np.float32)
            drr_pa = np.load(to_abs((row.get("drr_pa_path") or "").strip())).astype(np.float32)
            drr_lat = np.load(to_abs((row.get("drr_lat_path") or "").strip())).astype(np.float32)

            ct = center_crop_3d(ct, args.patch_size)
            drr_pa = drr_pa.astype(np.float32)
            drr_lat = drr_lat.astype(np.float32)

            drr = np.stack([drr_pa, drr_lat], axis=0)[None, ...]
            ct_t = torch.from_numpy(ct[None, None, ...]).to(device)
            drr_t = torch.from_numpy(drr).to(device)
            shape_dhw = (ct.shape[0], ct.shape[1], ct.shape[2])

            pred_b = baseline(drr_t, shape_dhw).cpu().numpy()[0, 0]
            pred_u_mean, _pred_u_logvar = uncertainty(drr_t, shape_dhw)
            pred_u = pred_u_mean.cpu().numpy()[0, 0]

            # Keep sampling deterministic per case for reproducibility.
            torch.manual_seed(args.seed + idx)
            pred_d = ddim_sample(
                diffusion,
                drr_t,
                shape_dhw,
                schedule,
                sample_steps=args.diffusion_sample_steps,
                clip_x0=True,
            ).cpu().numpy()[0, 0]

            err_b = np.abs(pred_b - ct)
            err_u = np.abs(pred_u - ct)
            err_d = np.abs(pred_d - ct)

            z = ct.shape[0] // 2
            gt_ax = ct[z]
            b_ax = pred_b[z]
            u_ax = pred_u[z]
            d_ax = pred_d[z]
            eb_ax = err_b[z]
            eu_ax = err_u[z]
            ed_ax = err_d[z]

            vmin, vmax = 0.0, 1.0
            emax = float(max(1e-6, np.quantile(np.concatenate([eb_ax.flatten(), eu_ax.flatten(), ed_ax.flatten()]), 0.99)))

            fig, axes = plt.subplots(1, 9, figsize=(23, 3.2))
            fig.suptitle(f"{case_id} | split={args.split} | z={z}", fontsize=11)

            panels = [
                (drr_pa, "DRR-PA", "gray", 0.0, 1.0),
                (drr_lat, "DRR-LAT", "gray", 0.0, 1.0),
                (gt_ax, "GT CT", "gray", vmin, vmax),
                (b_ax, "Baseline", "gray", vmin, vmax),
                (eb_ax, "|Err| B", "inferno", 0.0, emax),
                (u_ax, "Uncert Mean", "gray", vmin, vmax),
                (eu_ax, "|Err| U", "inferno", 0.0, emax),
                (d_ax, "Diffusion", "gray", vmin, vmax),
                (ed_ax, "|Err| D", "inferno", 0.0, emax),
            ]

            for ax, (img, title, cmap, lo, hi) in zip(axes, panels):
                ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
                ax.set_title(title, fontsize=9)
                ax.axis("off")

            fig.tight_layout(rect=[0, 0, 1, 0.93])
            out_png = out_dir / f"{idx + 1:02d}_{case_id}.png"
            fig.savefig(out_png, dpi=150)
            plt.close(fig)

            metrics_rows.append(
                {
                    "case_id": case_id,
                    "split": args.split,
                    "baseline_mae": mae(pred_b, ct),
                    "baseline_psnr": psnr(pred_b, ct),
                    "uncertainty_mae": mae(pred_u, ct),
                    "uncertainty_psnr": psnr(pred_u, ct),
                    "diffusion_mae": mae(pred_d, ct),
                    "diffusion_psnr": psnr(pred_d, ct),
                    "figure_path": str(out_png.relative_to(ROOT)).replace("\\", "/"),
                }
            )

    metrics_csv = ROOT / args.metrics_csv
    metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    with metrics_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "case_id",
                "split",
                "baseline_mae",
                "baseline_psnr",
                "uncertainty_mae",
                "uncertainty_psnr",
                "diffusion_mae",
                "diffusion_psnr",
                "figure_path",
            ],
        )
        writer.writeheader()
        for r in metrics_rows:
            writer.writerow(
                {
                    "case_id": r["case_id"],
                    "split": r["split"],
                    "baseline_mae": f"{float(r['baseline_mae']):.8f}",
                    "baseline_psnr": f"{float(r['baseline_psnr']):.8f}",
                    "uncertainty_mae": f"{float(r['uncertainty_mae']):.8f}",
                    "uncertainty_psnr": f"{float(r['uncertainty_psnr']):.8f}",
                    "diffusion_mae": f"{float(r['diffusion_mae']):.8f}",
                    "diffusion_psnr": f"{float(r['diffusion_psnr']):.8f}",
                    "figure_path": r["figure_path"],
                }
            )

    print(f"N_CASES={len(metrics_rows)}")
    print(f"OUT_DIR={out_dir}")
    print(f"METRICS_CSV={metrics_csv}")


if __name__ == "__main__":
    main()
