from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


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


def _load_geometry_tensor(row: dict[str, str], device):
    import torch

    geom_path = to_abs((row.get("geometry_path") or "").strip())
    angles = [0.0, 1.57079632679]
    if geom_path.exists():
        try:
            meta = json.loads(geom_path.read_text(encoding="utf-8"))
            vals = meta.get("angles_rad", angles)
            if isinstance(vals, list) and len(vals) >= 2:
                angles = [float(vals[0]), float(vals[1])]
        except Exception:
            pass
    return torch.tensor([angles], dtype=torch.float32, device=device)


def _uncertainty_guided_refine(mean, sigma, strength: float, sigma_scale: float):
    import torch

    if strength <= 0.0:
        return mean
    smooth = torch.nn.functional.avg_pool3d(mean, kernel_size=3, stride=1, padding=1)
    gate = torch.sigmoid((sigma - sigma_scale) / max(1e-6, sigma_scale))
    refined = (1.0 - strength * gate) * mean + (strength * gate) * smooth
    return refined.clamp(0.0, 1.0)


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


def _infer_from_model(args: argparse.Namespace) -> tuple[str, np.ndarray, np.ndarray]:
    try:
        import torch
    except Exception as exc:
        raise SystemExit(
            "PyTorch is required for --manifest/--model inference mode. "
            "Use an environment that has torch (for this repo typically .venv311), "
            "or install torch in the current environment."
        ) from exc
    from src.models.baseline_unet3d import BaselineXrayToCTNet
    from src.models.diffusion_unet3d import ConditionalDiffusionXrayToCTNet, DiffusionSchedule, ddim_sample
    from src.models.uncertainty_unet3d import build_uncertainty_model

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

    drr_t = torch.from_numpy(drr).to(device)
    shape_dhw = (ct.shape[0], ct.shape[1], ct.shape[2])
    geometry_t = _load_geometry_tensor(row, device)

    with torch.no_grad():
        if args.model == "baseline":
            checkpoint = args.checkpoint or _default_checkpoint(args.model)
            ckpt = torch.load(ROOT / checkpoint, map_location=device)
            model = BaselineXrayToCTNet(in_channels=2, base_channels=16).to(device)
            model.load_state_dict(ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt)
            model.eval()
            pred = model(drr_t, shape_dhw)

        elif args.model == "uncertainty":
            checkpoint = args.checkpoint or _default_checkpoint(args.model)
            ckpt = torch.load(ROOT / checkpoint, map_location=device)
            ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
            variant = ckpt_args.get("model_variant", "v1")
            base_channels = int(ckpt_args.get("base_channels", 16))
            model = build_uncertainty_model(model_variant=variant, in_channels=2, base_channels=base_channels).to(device)
            model.load_state_dict(ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt)
            model.eval()
            pred, logvar = model(drr_t, shape_dhw, geometry=geometry_t)
            if args.refine_uncertainty:
                sigma = torch.exp(0.5 * logvar.clamp(min=-6.0, max=2.0))
                pred = _uncertainty_guided_refine(pred, sigma, args.refine_strength, args.refine_sigma_scale)

        else:
            checkpoint = args.checkpoint or _default_checkpoint(args.model)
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
            pred = ddim_sample(model, drr_t, shape_dhw, schedule, sample_steps=args.diffusion_sample_steps, clip_x0=True)

    pred_np = pred.detach().cpu().numpy()[0, 0]
    return case_id, ct, pred_np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch a Napari desktop viewer for reconstructed CT volumes")
    parser.add_argument("--recon-npy", default=None, help="Path to reconstructed volume .npy")
    parser.add_argument("--gt-npy", default=None, help="Path to GT volume .npy")
    parser.add_argument("--name", default="case", help="Viewer title/case tag")

    parser.add_argument("--manifest", default="data/real_paired/index/manifest_real_paired.csv")
    parser.add_argument("--split", default="test", choices=["train", "val", "test", "ext"])
    parser.add_argument("--case-id", default=None)
    parser.add_argument("--case-index", type=int, default=0)
    parser.add_argument("--model", default="uncertainty", choices=["baseline", "uncertainty", "diffusion"])
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--diffusion-sample-steps", type=int, default=30)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--refine-uncertainty", action="store_true")
    parser.add_argument("--refine-strength", type=float, default=0.45)
    parser.add_argument("--refine-sigma-scale", type=float, default=0.12)

    parser.add_argument("--save-out-dir", default=None, help="Optional directory to save recon/gt/err volumes")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        import napari
    except Exception as exc:
        raise SystemExit(
            "Napari is not installed. Install with: pip install napari pyqt5"
        ) from exc

    if args.recon_npy:
        recon_path = Path(args.recon_npy)
        if not recon_path.is_absolute():
            recon_path = ROOT / recon_path
        recon = np.load(recon_path).astype(np.float32)

        if args.gt_npy:
            gt_path = Path(args.gt_npy)
            if not gt_path.is_absolute():
                gt_path = ROOT / gt_path
            gt = np.load(gt_path).astype(np.float32)
            case_name = args.name
        else:
            gt = None
            case_name = args.name
    else:
        case_name, gt, recon = _infer_from_model(args)

    viewer = napari.Viewer(title=f"Xray2CT Napari | {case_name}", ndisplay=2)

    if gt is not None:
        viewer.add_image(gt, name="GT", colormap="gray", blending="additive")

    viewer.add_image(recon, name="Reconstruction", colormap="green", blending="additive")

    if gt is not None:
        err = np.abs(recon - gt)
        viewer.add_image(err, name="AbsError", colormap="inferno", blending="additive")

    if args.save_out_dir:
        out_dir = Path(args.save_out_dir)
        if not out_dir.is_absolute():
            out_dir = ROOT / out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / f"{case_name}_recon.npy", recon.astype(np.float32))
        if gt is not None:
            np.save(out_dir / f"{case_name}_gt.npy", gt.astype(np.float32))
            np.save(out_dir / f"{case_name}_err.npy", np.abs(recon - gt).astype(np.float32))

    napari.run()


if __name__ == "__main__":
    main()
