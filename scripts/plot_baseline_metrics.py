from __future__ import annotations

import argparse
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _read_metrics(csv_path: Path):
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"No metric rows found in {csv_path}")

    epochs = [int(r["epoch"]) for r in rows]
    train_l1 = [float(r["train_l1"]) for r in rows]
    val_l1 = [float(r["val_l1"]) for r in rows]
    val_mae = [float(r["val_mae"]) for r in rows]
    val_psnr = [float(r["val_psnr"]) for r in rows]
    return epochs, train_l1, val_l1, val_mae, val_psnr


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot baseline training metrics from CSV")
    parser.add_argument("--metrics-csv", default="artifacts/baseline_metrics.csv", help="Input metrics CSV")
    parser.add_argument("--out-dir", default="artifacts", help="Directory to save plots")
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise SystemExit("matplotlib is required for plotting") from exc

    metrics_csv = ROOT / args.metrics_csv
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    epochs, train_l1, val_l1, val_mae, val_psnr = _read_metrics(metrics_csv)

    # Loss/MAE plot
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(epochs, train_l1, marker="o", label="train_l1")
    ax1.plot(epochs, val_l1, marker="o", label="val_l1")
    ax1.plot(epochs, val_mae, marker="o", label="val_mae")
    ax1.set_title("Baseline Loss Metrics")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Value")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    fig1.tight_layout()

    loss_png = out_dir / "baseline_loss_curves.png"
    fig1.savefig(loss_png, dpi=150)
    plt.close(fig1)

    # PSNR plot
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.plot(epochs, val_psnr, marker="o", color="tab:green", label="val_psnr")
    ax2.set_title("Baseline Validation PSNR")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("PSNR (dB)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    fig2.tight_layout()

    psnr_png = out_dir / "baseline_psnr_curve.png"
    fig2.savefig(psnr_png, dpi=150)
    plt.close(fig2)

    print(f"METRICS_CSV={metrics_csv}")
    print(f"LOSS_PLOT={loss_png}")
    print(f"PSNR_PLOT={psnr_png}")


if __name__ == "__main__":
    main()
