from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _run_command(cmd: list[str], dry_run: bool) -> None:
    print("CMD=" + " ".join(cmd))
    if dry_run:
        return
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline/uncertainty/diffusion eval and rebuild comparison")
    parser.add_argument("--python", default=None, help="Python executable to use (default: current interpreter)")
    parser.add_argument("--manifest", default="data/index/manifest.csv")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--diffusion-sample-steps", type=int, default=30)
    parser.add_argument("--baseline-checkpoint", default="artifacts/baseline_unet_best.pt")
    parser.add_argument("--uncertainty-checkpoint", default="artifacts/uncertainty_unet_best.pt")
    parser.add_argument("--diffusion-checkpoint", default="artifacts/diffusion_unet_best.pt")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    return parser.parse_args()


def _common_eval_args(args: argparse.Namespace) -> list[str]:
    out = [
        "--manifest",
        args.manifest,
        "--split",
        args.split,
        "--batch-size",
        str(args.batch_size),
        "--patch-size",
        str(args.patch_size),
        "--num-workers",
        str(args.num_workers),
    ]
    if args.limit is not None:
        out.extend(["--limit", str(args.limit)])
    if args.cpu:
        out.append("--cpu")
    return out


def main() -> None:
    args = parse_args()
    python_exe = args.python or sys.executable

    common = _common_eval_args(args)

    baseline_cmd = [
        python_exe,
        str(ROOT / "scripts" / "evaluate_baseline.py"),
        "--checkpoint",
        args.baseline_checkpoint,
        *common,
    ]

    uncertainty_cmd = [
        python_exe,
        str(ROOT / "scripts" / "evaluate_uncertainty_baseline.py"),
        "--checkpoint",
        args.uncertainty_checkpoint,
        *common,
    ]

    diffusion_cmd = [
        python_exe,
        str(ROOT / "scripts" / "evaluate_diffusion_baseline.py"),
        "--checkpoint",
        args.diffusion_checkpoint,
        "--sample-steps",
        str(args.diffusion_sample_steps),
        *common,
    ]

    compare_cmd = [python_exe, str(ROOT / "scripts" / "build_results_comparison.py")]

    print("PHASE=eval_baseline")
    _run_command(baseline_cmd, dry_run=args.dry_run)

    print("PHASE=eval_uncertainty")
    _run_command(uncertainty_cmd, dry_run=args.dry_run)

    print("PHASE=eval_diffusion")
    _run_command(diffusion_cmd, dry_run=args.dry_run)

    print("PHASE=build_comparison")
    _run_command(compare_cmd, dry_run=args.dry_run)

    print("DONE")


if __name__ == "__main__":
    main()
