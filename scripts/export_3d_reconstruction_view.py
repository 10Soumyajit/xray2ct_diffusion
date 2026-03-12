from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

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


def read_manifest_rows(path: Path, split: str) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if (r.get("split") or "").strip() == split]
    rows.sort(key=lambda r: (r.get("case_id") or ""))
    return rows


def to_abs(rel_path: str) -> Path:
    return ROOT / rel_path.replace("\\", "/")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export 3D view of reconstructed CT volume")
    parser.add_argument("--manifest", default="data/index/manifest.csv")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--case-id", default=None, help="Case ID to visualize (default: first case in split)")
    parser.add_argument("--case-index", type=int, default=0, help="Index within split if case-id is not provided")
    parser.add_argument("--model", default="diffusion", choices=["baseline", "uncertainty", "diffusion"])
    parser.add_argument("--checkpoint", default=None, help="Override checkpoint path")
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--diffusion-sample-steps", type=int, default=30)
    parser.add_argument("--threshold", type=float, default=0.45, help="Voxel threshold for 3D occupancy view")
    parser.add_argument("--voxel-stride", type=int, default=2, help="Downsample stride for 3D voxel rendering")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out-dir", default="artifacts/reconstruction_3d")
    return parser.parse_args()


def _default_checkpoint(model: str) -> str:
    if model == "baseline":
        return "artifacts/baseline_unet_best.pt"
    if model == "uncertainty":
        return "artifacts/uncertainty_unet_best.pt"
    return "artifacts/diffusion_unet_best.pt"


def _select_case(rows: list[dict[str, str]], case_id: str | None, case_index: int) -> dict[str, str]:
    if case_id:
        for row in rows:
            if (row.get("case_id") or "").strip() == case_id:
                return row
        raise SystemExit(f"Case not found in split: {case_id}")
    if case_index < 0 or case_index >= len(rows):
        raise SystemExit(f"case-index out of range: {case_index} for split with {len(rows)} cases")
    return rows[case_index]


def main() -> None:
    import matplotlib.pyplot as plt
    import torch

    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    rows = read_manifest_rows(ROOT / args.manifest, split=args.split)
    if not rows:
        raise SystemExit(f"No rows found for split={args.split}")
    row = _select_case(rows, case_id=args.case_id, case_index=args.case_index)

    case_id = (row.get("case_id") or "").strip()
    ct = np.load(to_abs((row.get("ct_path") or "").strip())).astype(np.float32)
    drr_pa = np.load(to_abs((row.get("drr_pa_path") or "").strip())).astype(np.float32)
    drr_lat = np.load(to_abs((row.get("drr_lat_path") or "").strip())).astype(np.float32)

    ct = center_crop_3d(ct, args.patch_size)
    drr = np.stack([drr_pa, drr_lat], axis=0)[None, ...].astype(np.float32)

    ct_t = torch.from_numpy(ct[None, None, ...]).to(device)
    drr_t = torch.from_numpy(drr).to(device)
    shape_dhw = (ct.shape[0], ct.shape[1], ct.shape[2])

    checkpoint = args.checkpoint or _default_checkpoint(args.model)
    try:
        ckpt = torch.load(ROOT / checkpoint, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(ROOT / checkpoint, map_location=device)
    except Exception:
        ckpt = torch.load(ROOT / checkpoint, map_location=device)

    with torch.no_grad():
        if args.model == "baseline":
            model = BaselineXrayToCTNet(in_channels=2, base_channels=16).to(device)
            model.load_state_dict(ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt)
            model.eval()
            pred = model(drr_t, shape_dhw)

        elif args.model == "uncertainty":
            ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
            variant = ckpt_args.get("model_variant", "v1")
            base_channels = int(ckpt_args.get("base_channels", 16))
            model = build_uncertainty_model(model_variant=variant, in_channels=2, base_channels=base_channels).to(device)
            model.load_state_dict(ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt)
            model.eval()
            pred, _logvar = model(drr_t, shape_dhw)

        else:
            ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
            base_channels = int(ckpt_args.get("base_channels", 16))
            timesteps = int(ckpt_args.get("timesteps", 200))
            beta_start = float(ckpt_args.get("beta_start", 1e-4))
            beta_end = float(ckpt_args.get("beta_end", 2e-2))

            model = ConditionalDiffusionXrayToCTNet(cond_channels=2, base_channels=base_channels).to(device)
            model.load_state_dict(ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt)
            model.eval()

            schedule = DiffusionSchedule(timesteps, beta_start=beta_start, beta_end=beta_end, device=device)
            pred = ddim_sample(
                model,
                drr_t,
                shape_dhw,
                schedule,
                sample_steps=args.diffusion_sample_steps,
                clip_x0=True,
            )

    pred_np = pred.detach().cpu().numpy()[0, 0]
    err_np = np.abs(pred_np - ct)

    stride = max(1, int(args.voxel_stride))
    gt_sub = ct[::stride, ::stride, ::stride]
    pr_sub = pred_np[::stride, ::stride, ::stride]

    thr = float(args.threshold)
    gt_occ = gt_sub >= thr
    pr_occ = pr_sub >= thr

    gt_colors = plt.cm.viridis(np.clip(gt_sub, 0.0, 1.0))
    pr_colors = plt.cm.viridis(np.clip(pr_sub, 0.0, 1.0))

    z = ct.shape[0] // 2

    fig = plt.figure(figsize=(16, 8))
    fig.suptitle(f"3D Reconstruction | case={case_id} | model={args.model}", fontsize=12)

    ax1 = fig.add_subplot(2, 3, 1, projection="3d")
    ax1.voxels(gt_occ, facecolors=gt_colors, edgecolor=None)
    ax1.set_title("GT CT (3D voxels)")
    ax1.set_axis_off()

    ax2 = fig.add_subplot(2, 3, 2, projection="3d")
    ax2.voxels(pr_occ, facecolors=pr_colors, edgecolor=None)
    ax2.set_title("Reconstructed CT (3D voxels)")
    ax2.set_axis_off()

    ax3 = fig.add_subplot(2, 3, 3)
    ax3.imshow(np.abs(gt_sub.max(axis=0) - pr_sub.max(axis=0)), cmap="inferno")
    ax3.set_title("|MIP diff| (axial projection)")
    ax3.axis("off")

    ax4 = fig.add_subplot(2, 3, 4)
    ax4.imshow(ct[z], cmap="gray", vmin=0.0, vmax=1.0)
    ax4.set_title("GT axial slice")
    ax4.axis("off")

    ax5 = fig.add_subplot(2, 3, 5)
    ax5.imshow(pred_np[z], cmap="gray", vmin=0.0, vmax=1.0)
    ax5.set_title("Recon axial slice")
    ax5.axis("off")

    ax6 = fig.add_subplot(2, 3, 6)
    emax = float(max(1e-6, np.quantile(err_np, 0.99)))
    ax6.imshow(err_np[z], cmap="inferno", vmin=0.0, vmax=emax)
    ax6.set_title("Absolute error slice")
    ax6.axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    base_name = f"{case_id}_{args.model}"
    out_png = out_dir / f"{base_name}_3dview.png"
    out_npy = out_dir / f"{base_name}_recon.npy"
    out_gt_npy = out_dir / f"{base_name}_gt.npy"
    out_txt = out_dir / f"{base_name}_metrics.txt"

    fig.savefig(out_png, dpi=170)
    plt.close(fig)

    np.save(out_npy, pred_np.astype(np.float32))
    np.save(out_gt_npy, ct.astype(np.float32))

    mae = float(np.mean(np.abs(pred_np - ct)))
    mse = float(np.mean((pred_np - ct) ** 2))
    mse = max(mse, 1e-12)
    psnr = float(20.0 * np.log10(1.0) - 10.0 * np.log10(mse))

    out_txt.write_text(
        "\n".join(
            [
                f"case_id={case_id}",
                f"split={args.split}",
                f"model={args.model}",
                f"checkpoint={checkpoint}",
                f"patch_size={args.patch_size}",
                f"threshold={args.threshold}",
                f"voxel_stride={args.voxel_stride}",
                f"mae={mae:.8f}",
                f"psnr={psnr:.8f}",
                f"png={out_png}",
                f"recon_npy={out_npy}",
                f"gt_npy={out_gt_npy}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"CASE_ID={case_id}")
    print(f"MODEL={args.model}")
    print(f"OUT_PNG={out_png}")
    print(f"OUT_RECON_NPY={out_npy}")
    print(f"OUT_GT_NPY={out_gt_npy}")
    print(f"OUT_METRICS={out_txt}")


if __name__ == "__main__":
    main()
