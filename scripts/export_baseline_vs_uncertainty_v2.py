from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export side-by-side baseline vs uncertainty-v2 comparison panels")
    parser.add_argument("--baseline-dir", default="artifacts/reconstruction_3d_improved_baseline")
    parser.add_argument("--uncertainty-dir", default="artifacts/reconstruction_3d_v2_final")
    parser.add_argument("--out-dir", default="artifacts/reconstruction_compare_baseline_uncertainty_v2")
    parser.add_argument("--metrics-csv", default="artifacts/reconstruction_compare_baseline_uncertainty_v2/summary.csv")
    parser.add_argument("--case-ids", nargs="*", default=None)
    return parser.parse_args()


def _collect_case_ids(baseline_dir: Path, uncertainty_dir: Path) -> list[str]:
    b_ids = {
        p.name.replace("_baseline_recon.npy", "")
        for p in baseline_dir.glob("*_baseline_recon.npy")
    }
    u_ids = {
        p.name.replace("_uncertainty_recon.npy", "")
        for p in uncertainty_dir.glob("*_uncertainty_recon.npy")
    }
    return sorted(b_ids & u_ids)


def _load_pair(case_id: str, baseline_dir: Path, uncertainty_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b_recon = np.load(baseline_dir / f"{case_id}_baseline_recon.npy").astype(np.float32)
    u_recon = np.load(uncertainty_dir / f"{case_id}_uncertainty_recon.npy").astype(np.float32)

    b_gt_path = baseline_dir / f"{case_id}_baseline_gt.npy"
    u_gt_path = uncertainty_dir / f"{case_id}_uncertainty_gt.npy"
    if b_gt_path.exists():
        gt = np.load(b_gt_path).astype(np.float32)
    elif u_gt_path.exists():
        gt = np.load(u_gt_path).astype(np.float32)
    else:
        raise FileNotFoundError(f"Missing GT npy for case {case_id}")

    return gt, b_recon, u_recon


def _mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def _psnr(a: np.ndarray, b: np.ndarray, max_value: float = 1.0) -> float:
    mse = float(np.mean((a - b) ** 2))
    mse = max(mse, 1e-12)
    return float(20.0 * np.log10(max_value) - 10.0 * np.log10(mse))


def main() -> None:
    import matplotlib.pyplot as plt

    args = parse_args()
    baseline_dir = ROOT / args.baseline_dir
    uncertainty_dir = ROOT / args.uncertainty_dir
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.case_ids:
        case_ids = list(args.case_ids)
    else:
        case_ids = _collect_case_ids(baseline_dir, uncertainty_dir)

    if not case_ids:
        raise SystemExit("No overlapping cases found between baseline and uncertainty directories.")

    rows: list[dict[str, str]] = []

    for case_id in case_ids:
        gt, b_recon, u_recon = _load_pair(case_id, baseline_dir, uncertainty_dir)
        b_err = np.abs(b_recon - gt)
        u_err = np.abs(u_recon - gt)

        z = gt.shape[0] // 2
        y = gt.shape[1] // 2

        emax = float(max(np.quantile(b_err, 0.99), np.quantile(u_err, 0.99), 1e-6))

        fig, axes = plt.subplots(2, 4, figsize=(14, 7))
        fig.suptitle(f"{case_id} | Baseline vs Uncertainty-v2", fontsize=12)

        panels = [
            (gt[z], "GT axial", "gray", 0.0, 1.0),
            (b_recon[z], "Baseline axial", "gray", 0.0, 1.0),
            (u_recon[z], "Uncertainty-v2 axial", "gray", 0.0, 1.0),
            (np.abs(b_recon[z] - u_recon[z]), "|Baseline-Uncertainty| axial", "inferno", 0.0, emax),
            (gt[:, y, :], "GT coronal", "gray", 0.0, 1.0),
            (b_err[z], "|Err| Baseline", "inferno", 0.0, emax),
            (u_err[z], "|Err| Uncertainty-v2", "inferno", 0.0, emax),
            (u_err[z] - b_err[z], "Err diff (U-B)", "bwr", -emax, emax),
        ]

        for ax, (img, title, cmap, lo, hi) in zip(axes.ravel(), panels):
            ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
            ax.set_title(title, fontsize=9)
            ax.axis("off")

        fig.tight_layout(rect=[0, 0, 1, 0.95])
        out_png = out_dir / f"{case_id}_baseline_vs_uncertainty_v2.png"
        fig.savefig(out_png, dpi=170)
        plt.close(fig)

        b_mae = _mae(b_recon, gt)
        u_mae = _mae(u_recon, gt)
        b_psnr = _psnr(b_recon, gt)
        u_psnr = _psnr(u_recon, gt)

        rows.append(
            {
                "case_id": case_id,
                "baseline_mae": f"{b_mae:.8f}",
                "uncertainty_v2_mae": f"{u_mae:.8f}",
                "baseline_psnr": f"{b_psnr:.8f}",
                "uncertainty_v2_psnr": f"{u_psnr:.8f}",
                "delta_mae_u_minus_b": f"{(u_mae - b_mae):.8f}",
                "delta_psnr_u_minus_b": f"{(u_psnr - b_psnr):.8f}",
                "panel_path": str(out_png.relative_to(ROOT)).replace('\\', '/'),
            }
        )

    metrics_csv = ROOT / args.metrics_csv
    metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    with metrics_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "case_id",
                "baseline_mae",
                "uncertainty_v2_mae",
                "baseline_psnr",
                "uncertainty_v2_psnr",
                "delta_mae_u_minus_b",
                "delta_psnr_u_minus_b",
                "panel_path",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"N_CASES={len(rows)}")
    print(f"OUT_DIR={out_dir}")
    print(f"METRICS_CSV={metrics_csv}")


if __name__ == "__main__":
    main()
