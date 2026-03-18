from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter, rotate

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics.reconstruction import ssim_3d_global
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


def default_checkpoint(model: str) -> str:
    if model == "baseline":
        return "artifacts/baseline_unet_best.pt"
    if model == "uncertainty":
        return "artifacts/uncertainty_unet_best.pt"
    return "artifacts/diffusion_unet_best.pt"


def pick_case(rows: list[dict[str, str]], case_id: str | None, case_index: int) -> dict[str, str]:
    if case_id:
        for row in rows:
            if (row.get("case_id") or "").strip() == case_id:
                return row
        raise SystemExit(f"Case not found in split: {case_id}")

    if case_index < 0 or case_index >= len(rows):
        raise SystemExit(f"case-index out of range: {case_index}; split has {len(rows)} cases")
    return rows[case_index]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export non-HTML 3D review pack (GIFs + PNG + volumes)")
    parser.add_argument("--manifest", default="data/index/manifest.csv")
    parser.add_argument("--split", default="test", choices=["train", "val", "test", "ext"])
    parser.add_argument("--case-id", default=None)
    parser.add_argument("--case-index", type=int, default=0)
    parser.add_argument("--model", default="diffusion", choices=["baseline", "uncertainty", "diffusion", "blend"])
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--baseline-checkpoint", default="artifacts/baseline_unet_best.pt")
    parser.add_argument("--uncertainty-checkpoint", default="artifacts/uncertainty_unet_v2_real_best.pt")
    parser.add_argument("--blend-alpha", type=float, default=0.8, help="Blend ratio: pred=(1-alpha)*baseline + alpha*uncertainty")
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--diffusion-sample-steps", type=int, default=30)
    parser.add_argument("--smooth-sigma", type=float, default=0.8, help="Gaussian smoothing sigma before rendering")
    parser.add_argument("--slice-step", type=int, default=2, help="Frame step for slice-scroll GIFs")
    parser.add_argument("--turntable-frames", type=int, default=48, help="Number of frames for rotating MIP GIF")
    parser.add_argument("--fps", type=int, default=10, help="FPS for generated GIFs")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out-dir", default="artifacts/reconstruction_3d_review")
    parser.add_argument("--output-prefix", default=None, help="Optional output prefix (default: case_model)")
    return parser.parse_args()


def _psnr(a: np.ndarray, b: np.ndarray, max_value: float = 1.0) -> float:
    mse = float(np.mean((a - b) ** 2))
    mse = max(mse, 1e-12)
    return float(20.0 * np.log10(max_value) - 10.0 * np.log10(mse))


def _slice_from_axis(vol: np.ndarray, axis: int, idx: int) -> np.ndarray:
    if axis == 0:
        return vol[idx, :, :]
    if axis == 1:
        return vol[:, idx, :]
    return vol[:, :, idx]


def _save_slice_scroll_gif(gt: np.ndarray, pred: np.ndarray, err: np.ndarray, axis: int, step: int, fps: int, out_path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib import animation

    axis_name = {0: "axial", 1: "coronal", 2: "sagittal"}[axis]
    n = gt.shape[axis]
    idxs = list(range(0, n, max(1, step)))
    if not idxs:
        idxs = [n // 2]

    vmax_err = float(max(np.quantile(err, 0.99), 1e-6))
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax in axes:
        ax.axis("off")

    im_gt = axes[0].imshow(_slice_from_axis(gt, axis, idxs[0]), cmap="gray", vmin=0.0, vmax=1.0)
    im_pr = axes[1].imshow(_slice_from_axis(pred, axis, idxs[0]), cmap="gray", vmin=0.0, vmax=1.0)
    im_er = axes[2].imshow(_slice_from_axis(err, axis, idxs[0]), cmap="inferno", vmin=0.0, vmax=vmax_err)
    axes[0].set_title("GT")
    axes[1].set_title("Prediction")
    axes[2].set_title("Abs Error")

    def _update(frame_idx: int):
        i = idxs[frame_idx]
        im_gt.set_data(_slice_from_axis(gt, axis, i))
        im_pr.set_data(_slice_from_axis(pred, axis, i))
        im_er.set_data(_slice_from_axis(err, axis, i))
        fig.suptitle(f"{axis_name} slice {i}/{n - 1}")
        return im_gt, im_pr, im_er

    ani = animation.FuncAnimation(fig, _update, frames=len(idxs), interval=max(20, int(1000 / max(1, fps))), blit=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ani.save(str(out_path), writer=animation.PillowWriter(fps=max(1, fps)))
    plt.close(fig)


def _save_turntable_mip_gif(gt: np.ndarray, pred: np.ndarray, err: np.ndarray, n_frames: int, fps: int, out_path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib import animation

    angles = np.linspace(0.0, 360.0, max(8, int(n_frames)), endpoint=False)
    vmax_err = float(max(np.quantile(err, 0.99), 1e-6))

    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax in axes:
        ax.axis("off")

    gt0 = np.max(gt, axis=0)
    pr0 = np.max(pred, axis=0)
    er0 = np.max(err, axis=0)

    im_gt = axes[0].imshow(gt0, cmap="gray", vmin=0.0, vmax=1.0)
    im_pr = axes[1].imshow(pr0, cmap="gray", vmin=0.0, vmax=1.0)
    im_er = axes[2].imshow(er0, cmap="inferno", vmin=0.0, vmax=vmax_err)
    axes[0].set_title("GT MIP")
    axes[1].set_title("Prediction MIP")
    axes[2].set_title("Error MIP")

    def _update(frame_idx: int):
        angle = float(angles[frame_idx])
        gt_rot = rotate(gt, angle=angle, axes=(1, 2), reshape=False, order=1, mode="nearest")
        pr_rot = rotate(pred, angle=angle, axes=(1, 2), reshape=False, order=1, mode="nearest")
        er_rot = np.abs(pr_rot - gt_rot)

        im_gt.set_data(np.max(gt_rot, axis=0))
        im_pr.set_data(np.max(pr_rot, axis=0))
        im_er.set_data(np.max(er_rot, axis=0))
        fig.suptitle(f"Rotating MIP view | angle={angle:.1f} deg")
        return im_gt, im_pr, im_er

    ani = animation.FuncAnimation(fig, _update, frames=len(angles), interval=max(20, int(1000 / max(1, fps))), blit=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ani.save(str(out_path), writer=animation.PillowWriter(fps=max(1, fps)))
    plt.close(fig)


def main() -> None:
    import torch
    import matplotlib.pyplot as plt

    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    rows = read_manifest_rows(ROOT / args.manifest, split=args.split)
    if not rows:
        raise SystemExit(f"No rows found for split={args.split}")
    row = pick_case(rows, case_id=args.case_id, case_index=args.case_index)

    case_id = (row.get("case_id") or "").strip()
    ct = np.load(to_abs((row.get("ct_path") or "").strip())).astype(np.float32)
    drr_pa = np.load(to_abs((row.get("drr_pa_path") or "").strip())).astype(np.float32)
    drr_lat = np.load(to_abs((row.get("drr_lat_path") or "").strip())).astype(np.float32)

    ct = center_crop_3d(ct, args.patch_size)
    drr = np.stack([drr_pa, drr_lat], axis=0)[None, ...].astype(np.float32)

    ct_t = torch.from_numpy(ct[None, None, ...]).to(device)
    drr_t = torch.from_numpy(drr).to(device)
    shape_dhw = (ct.shape[0], ct.shape[1], ct.shape[2])

    with torch.no_grad():
        if args.model == "baseline":
            checkpoint = args.checkpoint or default_checkpoint(args.model)
            try:
                ckpt = torch.load(ROOT / checkpoint, map_location=device, weights_only=True)
            except TypeError:
                ckpt = torch.load(ROOT / checkpoint, map_location=device)
            except Exception:
                ckpt = torch.load(ROOT / checkpoint, map_location=device)

            model = BaselineXrayToCTNet(in_channels=2, base_channels=16).to(device)
            model.load_state_dict(ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt)
            model.eval()
            pred = model(drr_t, shape_dhw)

        elif args.model == "uncertainty":
            checkpoint = args.checkpoint or default_checkpoint(args.model)
            try:
                ckpt = torch.load(ROOT / checkpoint, map_location=device, weights_only=True)
            except TypeError:
                ckpt = torch.load(ROOT / checkpoint, map_location=device)
            except Exception:
                ckpt = torch.load(ROOT / checkpoint, map_location=device)

            ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
            variant = ckpt_args.get("model_variant", "v1")
            base_channels = int(ckpt_args.get("base_channels", 16))
            model = build_uncertainty_model(model_variant=variant, in_channels=2, base_channels=base_channels).to(device)
            model.load_state_dict(ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt)
            model.eval()
            pred, _ = model(drr_t, shape_dhw)

        elif args.model == "blend":
            b_path = ROOT / args.baseline_checkpoint
            u_path = ROOT / args.uncertainty_checkpoint
            b_ckpt = torch.load(b_path, map_location=device)
            u_ckpt = torch.load(u_path, map_location=device)

            b_model = BaselineXrayToCTNet(in_channels=2, base_channels=16).to(device)
            b_model.load_state_dict(b_ckpt["model_state"] if isinstance(b_ckpt, dict) and "model_state" in b_ckpt else b_ckpt)
            b_model.eval()

            u_args = u_ckpt.get("args", {}) if isinstance(u_ckpt, dict) else {}
            u_variant = u_args.get("model_variant", "v2")
            u_base_channels = int(u_args.get("base_channels", 16))
            u_model = build_uncertainty_model(model_variant=u_variant, in_channels=2, base_channels=u_base_channels).to(device)
            u_model.load_state_dict(u_ckpt["model_state"] if isinstance(u_ckpt, dict) and "model_state" in u_ckpt else u_ckpt)
            u_model.eval()

            pred_b = b_model(drr_t, shape_dhw)
            pred_u, _ = u_model(drr_t, shape_dhw)
            alpha = float(min(1.0, max(0.0, args.blend_alpha)))
            pred = (1.0 - alpha) * pred_b + alpha * pred_u
            checkpoint = f"blend(b={args.baseline_checkpoint},u={args.uncertainty_checkpoint},alpha={alpha:.3f})"

        else:
            checkpoint = args.checkpoint or default_checkpoint(args.model)
            try:
                ckpt = torch.load(ROOT / checkpoint, map_location=device, weights_only=True)
            except TypeError:
                ckpt = torch.load(ROOT / checkpoint, map_location=device)
            except Exception:
                ckpt = torch.load(ROOT / checkpoint, map_location=device)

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
    gt_np = ct
    err_np = np.abs(pred_np - gt_np)

    if args.smooth_sigma > 0:
        pred_np = gaussian_filter(pred_np, sigma=float(args.smooth_sigma))
        gt_np = gaussian_filter(gt_np, sigma=float(args.smooth_sigma))
        err_np = np.abs(pred_np - gt_np)

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = (args.output_prefix or f"{case_id}_{args.model}").strip()
    out_pred = out_dir / f"{prefix}_recon.npy"
    out_gt = out_dir / f"{prefix}_gt.npy"
    out_err = out_dir / f"{prefix}_err.npy"
    np.save(out_pred, pred_np.astype(np.float32))
    np.save(out_gt, gt_np.astype(np.float32))
    np.save(out_err, err_np.astype(np.float32))

    z = gt_np.shape[0] // 2
    y = gt_np.shape[1] // 2
    x = gt_np.shape[2] // 2
    vmax_err = float(max(np.quantile(err_np, 0.99), 1e-6))

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    panels = [
        (gt_np[z], "GT axial", "gray", 0.0, 1.0),
        (pred_np[z], "Pred axial", "gray", 0.0, 1.0),
        (err_np[z], "Err axial", "inferno", 0.0, vmax_err),
        (gt_np[:, y, :], "GT coronal", "gray", 0.0, 1.0),
        (pred_np[:, y, :], "Pred coronal", "gray", 0.0, 1.0),
        (gt_np[:, :, x], "GT sagittal", "gray", 0.0, 1.0),
    ]
    for ax, (img, title, cmap, lo, hi) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    out_panel = out_dir / f"{prefix}_panel.png"
    fig.savefig(out_panel, dpi=170)
    plt.close(fig)

    out_ax = out_dir / f"{prefix}_axial_scroll.gif"
    out_co = out_dir / f"{prefix}_coronal_scroll.gif"
    out_sa = out_dir / f"{prefix}_sagittal_scroll.gif"
    out_turn = out_dir / f"{prefix}_turntable_mip.gif"
    _save_slice_scroll_gif(gt_np, pred_np, err_np, axis=0, step=args.slice_step, fps=args.fps, out_path=out_ax)
    _save_slice_scroll_gif(gt_np, pred_np, err_np, axis=1, step=args.slice_step, fps=args.fps, out_path=out_co)
    _save_slice_scroll_gif(gt_np, pred_np, err_np, axis=2, step=args.slice_step, fps=args.fps, out_path=out_sa)
    _save_turntable_mip_gif(gt_np, pred_np, err_np, n_frames=args.turntable_frames, fps=args.fps, out_path=out_turn)

    mae = float(np.mean(np.abs(pred_np - gt_np)))
    psnr = _psnr(pred_np, gt_np)
    try:
        import torch
        ssim = ssim_3d_global(torch.from_numpy(pred_np[None, None]), torch.from_numpy(gt_np[None, None]))
    except Exception:
        ssim = float("nan")

    out_txt = out_dir / f"{prefix}_summary.txt"
    out_txt.write_text(
        "\n".join(
            [
                f"case_id={case_id}",
                f"model={args.model}",
                f"checkpoint={checkpoint}",
                f"patch_size={args.patch_size}",
                f"mae={mae:.8f}",
                f"psnr={psnr:.8f}",
                f"ssim={ssim:.8f}",
                f"panel_png={out_panel}",
                f"turntable_gif={out_turn}",
                f"axial_gif={out_ax}",
                f"coronal_gif={out_co}",
                f"sagittal_gif={out_sa}",
                f"recon_npy={out_pred}",
                f"gt_npy={out_gt}",
                f"err_npy={out_err}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"CASE_ID={case_id}")
    print(f"MODEL={args.model}")
    print(f"PANEL_PNG={out_panel}")
    print(f"TURNTABLE_GIF={out_turn}")
    print(f"AXIAL_GIF={out_ax}")
    print(f"CORONAL_GIF={out_co}")
    print(f"SAGITTAL_GIF={out_sa}")
    print(f"RECON_NPY={out_pred}")
    print(f"GT_NPY={out_gt}")
    print(f"SUMMARY_TXT={out_txt}")


if __name__ == "__main__":
    main()
