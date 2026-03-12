from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import webbrowser

import numpy as np
from scipy.ndimage import gaussian_filter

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
    parser = argparse.ArgumentParser(description="Launch interactive real-time 3D CT reconstruction viewer")
    parser.add_argument("--manifest", default="data/index/manifest.csv")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--case-id", default=None)
    parser.add_argument("--case-index", type=int, default=0)
    parser.add_argument("--model", default="diffusion", choices=["baseline", "uncertainty", "diffusion"])
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--diffusion-sample-steps", type=int, default=30)
    parser.add_argument("--downsample", type=int, default=1, help="Base downsample factor for interactive rendering speed")
    parser.add_argument("--max-voxels", type=int, default=180000, help="Auto-increase downsample to stay below this voxel budget")
    parser.add_argument("--smooth-sigma", type=float, default=0.8, help="Gaussian smoothing sigma before rendering")
    parser.add_argument("--surface-quantile", type=float, default=0.72, help="Quantile used for surface iso-threshold")
    parser.add_argument("--surface-count", type=int, default=20, help="Number of iso-surfaces for 3D rendering")
    parser.add_argument("--lung-low", type=float, default=0.08, help="Lower bound for lung-window rendering")
    parser.add_argument("--lung-high", type=float, default=0.38, help="Upper bound for lung-window rendering")
    parser.add_argument("--threshold-min", type=float, default=0.25)
    parser.add_argument("--threshold-max", type=float, default=0.70)
    parser.add_argument("--threshold-steps", type=int, default=10)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out-html", default="artifacts/reconstruction_3d/interactive_view.html")
    parser.add_argument("--open-browser", action="store_true", help="Open generated HTML in default browser")
    return parser.parse_args()


def main() -> None:
    import torch
    import plotly.graph_objects as go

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

    checkpoint = args.checkpoint or default_checkpoint(args.model)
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
            pred, _ = model(drr_t, shape_dhw)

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
    gt_np = ct
    err_np = np.abs(pred_np - gt_np)

    if args.smooth_sigma > 0:
        pred_np = gaussian_filter(pred_np, sigma=float(args.smooth_sigma))
        gt_np = gaussian_filter(gt_np, sigma=float(args.smooth_sigma))
        err_np = np.abs(pred_np - gt_np)

    stride = max(1, int(args.downsample))
    max_voxels = max(20000, int(args.max_voxels))
    total_voxels = int(pred_np.size / (stride ** 3))
    if total_voxels > max_voxels:
        ratio = (total_voxels / max_voxels) ** (1.0 / 3.0)
        stride = max(stride, int(np.ceil(ratio)))

    pred_ds = pred_np[::stride, ::stride, ::stride]
    gt_ds = gt_np[::stride, ::stride, ::stride]
    err_ds = err_np[::stride, ::stride, ::stride]

    nx, ny, nz = pred_ds.shape
    x, y, z = np.mgrid[0:nx, 0:ny, 0:nz]

    q_surface_pred = float(np.quantile(pred_ds, min(max(args.surface_quantile, 0.01), 0.99)))
    q_surface_gt = float(np.quantile(gt_ds, min(max(args.surface_quantile, 0.01), 0.99)))

    tmin = float(args.threshold_min)
    tmax = float(args.threshold_max)
    nsteps = max(2, int(args.threshold_steps))
    thresholds = np.linspace(tmin, tmax, nsteps)
    thresholds = np.clip(thresholds, 0.0, 1.0)

    lung_low = float(max(0.0, min(args.lung_low, 1.0)))
    lung_high = float(max(lung_low + 1e-3, min(args.lung_high, 1.0)))

    pred_lung = np.clip((pred_ds - lung_low) / max(lung_high - lung_low, 1e-6), 0.0, 1.0)
    gt_lung = np.clip((gt_ds - lung_low) / max(lung_high - lung_low, 1e-6), 0.0, 1.0)

    err_lo = float(np.quantile(err_ds, 0.70))
    err_hi = float(max(np.quantile(err_ds, 0.995), err_lo + 1e-5))

    surface_count = max(8, int(args.surface_count))

    pred_surface_trace = go.Isosurface(
        x=x.flatten(),
        y=y.flatten(),
        z=z.flatten(),
        value=pred_ds.flatten(),
        isomin=max(float(thresholds[0]), q_surface_pred * 0.7),
        isomax=1.0,
        opacity=0.22,
        surface_count=surface_count,
        colorscale="Viridis",
        showscale=False,
        caps=dict(x_show=False, y_show=False, z_show=False),
        name="PredictionSurface",
        visible=True,
    )

    pred_lung_trace = go.Volume(
        x=x.flatten(),
        y=y.flatten(),
        z=z.flatten(),
        value=pred_lung.flatten(),
        isomin=0.15,
        isomax=1.0,
        opacity=0.10,
        surface_count=max(10, surface_count // 2),
        colorscale="Ice",
        showscale=False,
        name="PredictionLungWindow",
        visible=False,
    )

    gt_surface_trace = go.Isosurface(
        x=x.flatten(),
        y=y.flatten(),
        z=z.flatten(),
        value=gt_ds.flatten(),
        isomin=max(float(thresholds[0]), q_surface_gt * 0.7),
        isomax=1.0,
        opacity=0.22,
        surface_count=surface_count,
        colorscale="Blues",
        showscale=False,
        caps=dict(x_show=False, y_show=False, z_show=False),
        name="GroundTruthSurface",
        visible=False,
    )

    gt_lung_trace = go.Volume(
        x=x.flatten(),
        y=y.flatten(),
        z=z.flatten(),
        value=gt_lung.flatten(),
        isomin=0.15,
        isomax=1.0,
        opacity=0.10,
        surface_count=max(10, surface_count // 2),
        colorscale="Ice",
        showscale=False,
        name="GroundTruthLungWindow",
        visible=False,
    )

    err_trace = go.Volume(
        x=x.flatten(),
        y=y.flatten(),
        z=z.flatten(),
        value=err_ds.flatten(),
        isomin=err_lo,
        isomax=err_hi,
        opacity=0.13,
        surface_count=max(10, surface_count // 2),
        colorscale="Inferno",
        showscale=False,
        name="AbsError",
        visible=False,
    )

    fig = go.Figure(data=[pred_surface_trace, pred_lung_trace, gt_surface_trace, gt_lung_trace, err_trace])

    slider_steps = []
    for thr in thresholds:
        step = {
            "method": "restyle",
            "args": [
                {
                    "isomin": [
                        max(float(thr), q_surface_pred * 0.5),
                        0.15,
                        max(float(thr), q_surface_gt * 0.5),
                        0.15,
                        err_lo,
                    ]
                }
            ],
            "label": f"{thr:.2f}",
        }
        slider_steps.append(step)

    fig.update_layout(
        title=(
            f"Interactive 3D CT Reconstruction | case={case_id} | model={args.model}"
            f" | rotate/zoom/pan with mouse | stride={stride}"
        ),
        scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False, zaxis_visible=False),
        margin=dict(l=0, r=0, t=55, b=0),
        annotations=[
            {
                "text": (
                    f"Lung window=[{lung_low:.2f},{lung_high:.2f}], "
                    f"surface_q={args.surface_quantile:.2f}, smooth_sigma={args.smooth_sigma:.2f}"
                ),
                "x": 0.01,
                "y": 1.02,
                "xref": "paper",
                "yref": "paper",
                "showarrow": False,
                "font": {"size": 11},
            }
        ],
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.01,
                "y": 1.08,
                "buttons": [
                    {
                        "label": "Pred Surface",
                        "method": "update",
                        "args": [{"visible": [True, False, False, False, False]}],
                    },
                    {
                        "label": "Pred Lung",
                        "method": "update",
                        "args": [{"visible": [False, True, False, False, False]}],
                    },
                    {
                        "label": "GT Surface",
                        "method": "update",
                        "args": [{"visible": [False, False, True, False, False]}],
                    },
                    {
                        "label": "GT Lung",
                        "method": "update",
                        "args": [{"visible": [False, False, False, True, False]}],
                    },
                    {
                        "label": "Abs Error",
                        "method": "update",
                        "args": [{"visible": [False, False, False, False, True]}],
                    },
                    {
                        "label": "Overlay",
                        "method": "update",
                        "args": [{"visible": [True, True, False, False, False]}],
                    },
                ],
            }
        ],
        sliders=[
            {
                "active": 0,
                "x": 0.18,
                "y": 1.08,
                "len": 0.8,
                "pad": {"b": 0, "t": 0},
                "currentvalue": {"prefix": "Threshold: "},
                "steps": slider_steps,
            }
        ],
    )

    out_html = ROOT / args.out_html
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html), include_plotlyjs=True, full_html=True)

    # Save reconstructed/GT volume for downstream volumetric analysis tools.
    out_pred = out_html.with_name(out_html.stem + f"_{case_id}_{args.model}_recon.npy")
    out_gt = out_html.with_name(out_html.stem + f"_{case_id}_{args.model}_gt.npy")
    np.save(out_pred, pred_np.astype(np.float32))
    np.save(out_gt, gt_np.astype(np.float32))

    print(f"CASE_ID={case_id}")
    print(f"MODEL={args.model}")
    print(f"RENDER_STRIDE={stride}")
    print(f"LUNG_WINDOW={lung_low:.3f},{lung_high:.3f}")
    print(f"HTML={out_html}")
    print(f"RECON_NPY={out_pred}")
    print(f"GT_NPY={out_gt}")

    if args.open_browser:
        webbrowser.open(out_html.resolve().as_uri())


if __name__ == "__main__":
    main()
