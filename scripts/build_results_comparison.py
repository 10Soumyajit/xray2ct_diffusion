from __future__ import annotations

import argparse
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _read_first_row(csv_path: Path) -> dict[str, str]:
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"No rows found in {csv_path}")
    return rows[0]


def _format_float(value: str | None, digits: int = 6) -> str:
    if value is None or value == "":
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except ValueError:
        return value


def build_rows(baseline: dict[str, str], uncertainty: dict[str, str], diffusion: dict[str, str]) -> list[dict[str, str]]:
    return [
        {
            "model": "baseline_unet",
            "split": baseline.get("split", "test"),
            "n_cases": baseline.get("n_cases", ""),
            "mean_l1": _format_float(baseline.get("mean_l1")),
            "mean_mae": _format_float(baseline.get("mean_mae")),
            "mean_psnr": _format_float(baseline.get("mean_psnr")),
            "mean_ssim": _format_float(baseline.get("mean_ssim")),
            "mean_dice_lung_proxy": _format_float(baseline.get("mean_dice_lung_proxy")),
            "mean_dice_liver_proxy": _format_float(baseline.get("mean_dice_liver_proxy")),
            "mean_dice_bone_proxy": _format_float(baseline.get("mean_dice_bone_proxy")),
            "mean_nll": "",
            "mean_sigma": "",
            "mean_cov_1sigma": "",
            "mean_cov_2sigma": "",
            "checkpoint": baseline.get("checkpoint", ""),
            "notes": "deterministic baseline",
        },
        {
            "model": "uncertainty_unet",
            "split": uncertainty.get("split", "test"),
            "n_cases": uncertainty.get("n_cases", ""),
            "mean_l1": _format_float(uncertainty.get("mean_l1")),
            "mean_mae": _format_float(uncertainty.get("mean_mae")),
            "mean_psnr": _format_float(uncertainty.get("mean_psnr")),
            "mean_ssim": _format_float(uncertainty.get("mean_ssim")),
            "mean_dice_lung_proxy": _format_float(uncertainty.get("mean_dice_lung_proxy")),
            "mean_dice_liver_proxy": _format_float(uncertainty.get("mean_dice_liver_proxy")),
            "mean_dice_bone_proxy": _format_float(uncertainty.get("mean_dice_bone_proxy")),
            "mean_nll": _format_float(uncertainty.get("mean_nll")),
            "mean_sigma": _format_float(uncertainty.get("mean_sigma")),
            "mean_cov_1sigma": _format_float(uncertainty.get("mean_cov_1sigma")),
            "mean_cov_2sigma": _format_float(uncertainty.get("mean_cov_2sigma")),
            "checkpoint": uncertainty.get("checkpoint", ""),
            "notes": "probabilistic (Gaussian NLL)",
        },
        {
            "model": "diffusion_unet",
            "split": diffusion.get("split", "test"),
            "n_cases": diffusion.get("n_cases", ""),
            "mean_l1": _format_float(diffusion.get("mean_l1")),
            "mean_mae": _format_float(diffusion.get("mean_mae")),
            "mean_psnr": _format_float(diffusion.get("mean_psnr")),
            "mean_ssim": _format_float(diffusion.get("mean_ssim")),
            "mean_dice_lung_proxy": _format_float(diffusion.get("mean_dice_lung_proxy")),
            "mean_dice_liver_proxy": _format_float(diffusion.get("mean_dice_liver_proxy")),
            "mean_dice_bone_proxy": _format_float(diffusion.get("mean_dice_bone_proxy")),
            "mean_nll": "",
            "mean_sigma": "",
            "mean_cov_1sigma": "",
            "mean_cov_2sigma": "",
            "checkpoint": diffusion.get("checkpoint", ""),
            "notes": f"conditional diffusion (sample_steps={diffusion.get('sample_steps', '')})",
        },
    ]


def write_csv(rows: list[dict[str, str]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "split",
        "n_cases",
        "mean_l1",
        "mean_mae",
        "mean_psnr",
        "mean_ssim",
        "mean_dice_lung_proxy",
        "mean_dice_liver_proxy",
        "mean_dice_bone_proxy",
        "mean_nll",
        "mean_sigma",
        "mean_cov_1sigma",
        "mean_cov_2sigma",
        "checkpoint",
        "notes",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: list[dict[str, str]], out_md: Path) -> None:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "model",
        "n_cases",
        "mean_mae",
        "mean_psnr",
        "mean_ssim",
        "mean_dice_lung_proxy",
        "mean_dice_liver_proxy",
        "mean_dice_bone_proxy",
        "mean_nll",
        "mean_sigma",
        "cov_1sigma",
        "cov_2sigma",
        "checkpoint",
    ]
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    r["model"],
                    r["n_cases"],
                    r["mean_mae"],
                    r["mean_psnr"],
                    r["mean_ssim"],
                    r["mean_dice_lung_proxy"],
                    r["mean_dice_liver_proxy"],
                    r["mean_dice_bone_proxy"],
                    r["mean_nll"],
                    r["mean_sigma"],
                    r["mean_cov_1sigma"],
                    r["mean_cov_2sigma"],
                    r["checkpoint"],
                ]
            )
            + " |"
        )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build consolidated model comparison table")
    parser.add_argument("--baseline", default="artifacts/test_metrics.csv")
    parser.add_argument("--uncertainty", default="artifacts/test_uncertainty_metrics.csv")
    parser.add_argument("--diffusion", default="artifacts/test_diffusion_metrics.csv")
    parser.add_argument("--out-csv", default="artifacts/results_model_comparison.csv")
    parser.add_argument("--out-md", default="artifacts/results_model_comparison.md")
    args = parser.parse_args()

    baseline = _read_first_row(ROOT / args.baseline)
    uncertainty = _read_first_row(ROOT / args.uncertainty)
    diffusion = _read_first_row(ROOT / args.diffusion)

    rows = build_rows(baseline, uncertainty, diffusion)
    out_csv = ROOT / args.out_csv
    out_md = ROOT / args.out_md
    write_csv(rows, out_csv)
    write_markdown(rows, out_md)

    print(f"BASELINE={ROOT / args.baseline}")
    print(f"UNCERTAINTY={ROOT / args.uncertainty}")
    print(f"DIFFUSION={ROOT / args.diffusion}")
    print(f"OUT_CSV={out_csv}")
    print(f"OUT_MD={out_md}")


if __name__ == "__main__":
    main()
