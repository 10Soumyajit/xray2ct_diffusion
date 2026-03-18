from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _read_summary(csv_path: Path) -> dict[str, str]:
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"No summary rows found in {csv_path}")
    return rows[0]


def _read_per_case(csv_path: Path) -> tuple[list[float], list[float], list[float], list[float]]:
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"No per-case rows found in {csv_path}")

    sigma = [float(r["mean_sigma"]) for r in rows]
    mae = [float(r["mae"]) for r in rows]
    cov1 = [float(r["cov_1sigma"]) for r in rows]
    cov2 = [float(r["cov_2sigma"]) for r in rows]
    return sigma, mae, cov1, cov2


def _pearson_corr(x: list[float], y: list[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return float("nan")
    mean_x = sum(x) / len(x)
    mean_y = sum(y) / len(y)
    num = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
    den_x = math.sqrt(sum((a - mean_x) ** 2 for a in x))
    den_y = math.sqrt(sum((b - mean_y) ** 2 for b in y))
    den = den_x * den_y
    if den == 0:
        return float("nan")
    return num / den


def _linear_fit(x: list[float], y: list[float]) -> tuple[float, float] | None:
    if len(x) != len(y) or len(x) < 2:
        return None
    mean_x = sum(x) / len(x)
    mean_y = sum(y) / len(y)
    var_x = sum((a - mean_x) ** 2 for a in x)
    if var_x == 0:
        return None
    cov_xy = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
    slope = cov_xy / var_x
    intercept = mean_y - slope * mean_x
    return slope, intercept


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot uncertainty calibration and coverage figures")
    parser.add_argument("--summary-csv", default="artifacts/test_uncertainty_metrics.csv")
    parser.add_argument("--per-case-csv", default="artifacts/test_uncertainty_metrics_per_case.csv")
    parser.add_argument("--out-dir", default="artifacts")
    parser.add_argument("--out-name", default="uncertainty_calibration_coverage.png")
    parser.add_argument("--hist-out-name", default="uncertainty_coverage_histograms.png")
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise SystemExit("matplotlib is required for plotting") from exc

    summary_csv = ROOT / args.summary_csv
    per_case_csv = ROOT / args.per_case_csv
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / args.out_name
    hist_out_png = out_dir / args.hist_out_name

    summary = _read_summary(summary_csv)
    sigma, mae, cov1_per_case, cov2_per_case = _read_per_case(per_case_csv)

    expected = [0.6827, 0.9545]
    observed = [
        float(summary.get("mean_cov_1sigma", sum(cov1_per_case) / len(cov1_per_case))),
        float(summary.get("mean_cov_2sigma", sum(cov2_per_case) / len(cov2_per_case))),
    ]

    corr = _pearson_corr(sigma, mae)
    fit = _linear_fit(sigma, mae)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    x = [0, 1]
    width = 0.36
    ax1.bar([xi - width / 2 for xi in x], expected, width=width, label="expected", color="tab:gray", alpha=0.8)
    ax1.bar([xi + width / 2 for xi in x], observed, width=width, label="observed", color="tab:blue", alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["1σ", "2σ"])
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("Coverage")
    ax1.set_title("Coverage Calibration")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend()

    ax2.scatter(sigma, mae, s=18, alpha=0.8, color="tab:green")
    if fit is not None:
        slope, intercept = fit
        xmin = min(sigma)
        xmax = max(sigma)
        ax2.plot([xmin, xmax], [slope * xmin + intercept, slope * xmax + intercept], color="tab:red", linewidth=2)
    corr_txt = f"r={corr:.3f}" if not math.isnan(corr) else "r=nan"
    ax2.set_title(f"Per-case Sigma vs MAE ({corr_txt})")
    ax2.set_xlabel("Mean predicted sigma per case")
    ax2.set_ylabel("MAE per case")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    fig_h, (axh1, axh2) = plt.subplots(1, 2, figsize=(12, 5))

    bins = [i / 20.0 for i in range(21)]
    axh1.hist(cov1_per_case, bins=bins, color="tab:blue", alpha=0.8, edgecolor="white")
    axh1.axvline(0.6827, color="tab:red", linestyle="--", linewidth=2, label="expected 1σ")
    axh1.set_title("Per-case 1σ Coverage Histogram")
    axh1.set_xlabel("Coverage")
    axh1.set_ylabel("Case count")
    axh1.set_xlim(0.0, 1.0)
    axh1.grid(True, axis="y", alpha=0.3)
    axh1.legend()

    axh2.hist(cov2_per_case, bins=bins, color="tab:purple", alpha=0.8, edgecolor="white")
    axh2.axvline(0.9545, color="tab:red", linestyle="--", linewidth=2, label="expected 2σ")
    axh2.set_title("Per-case 2σ Coverage Histogram")
    axh2.set_xlabel("Coverage")
    axh2.set_ylabel("Case count")
    axh2.set_xlim(0.0, 1.0)
    axh2.grid(True, axis="y", alpha=0.3)
    axh2.legend()

    fig_h.tight_layout()
    fig_h.savefig(hist_out_png, dpi=150)
    plt.close(fig_h)

    print(f"SUMMARY_CSV={summary_csv}")
    print(f"PER_CASE_CSV={per_case_csv}")
    print(f"CALIBRATION_PLOT={out_png}")
    print(f"COVERAGE_HIST_PLOT={hist_out_png}")


if __name__ == "__main__":
    main()
