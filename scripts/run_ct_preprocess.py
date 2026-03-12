from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocess.ct_preprocess import PreprocessConfig, process_jobs, write_preprocess_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CT preprocessing from planned job CSV")
    parser.add_argument("--jobs-csv", default="data/index/ct_preprocess_jobs.csv", help="Input jobs CSV from prepare_ct_jobs.py")
    parser.add_argument("--report-csv", default="data/qc/ct_preprocess_report.csv", help="Output report CSV")
    parser.add_argument("--target-spacing", nargs=3, type=float, default=[1.5, 1.5, 1.5], metavar=("Z", "Y", "X"), help="Target spacing (mm) in z y x")
    parser.add_argument("--hu-clip", nargs=2, type=float, default=[-1000.0, 400.0], metavar=("LOW", "HIGH"), help="HU clipping range")
    parser.add_argument("--no-normalize", action="store_true", help="Disable min-max normalization after HU clipping")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of jobs for quick test")
    parser.add_argument("--progress-every", type=int, default=25, help="Print progress every N jobs")
    parser.add_argument("--dry-run", action="store_true", help="Read/transform data without writing outputs")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing ct.npy outputs")
    args = parser.parse_args()

    config = PreprocessConfig(
        target_spacing_zyx=(args.target_spacing[0], args.target_spacing[1], args.target_spacing[2]),
        hu_clip=(args.hu_clip[0], args.hu_clip[1]),
        normalize=not args.no_normalize,
    )

    results = process_jobs(
        jobs_csv=ROOT / args.jobs_csv,
        config=config,
        dry_run=args.dry_run,
        skip_existing=not args.overwrite,
        limit=args.limit,
        progress_every=args.progress_every,
    )
    write_preprocess_report(results, ROOT / args.report_csv)

    total = len(results)
    success = sum(1 for item in results if item.success)
    fail = total - success

    print(f"Preprocess report: {args.report_csv}")
    print(f"Jobs run: {total}")
    print(f"Success: {success}")
    print(f"Failed: {fail}")

    if fail > 0:
        examples = [item for item in results if not item.success][:5]
        print("Failure examples:")
        for item in examples:
            print(f"- {item.case_id}: {item.message}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
