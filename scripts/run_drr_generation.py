from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocess.drr_generate import DRRConfig, process_drr_jobs, write_drr_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PA/LAT DRRs from preprocessed CT volumes")
    parser.add_argument("--jobs-csv", default="data/index/ct_preprocess_jobs.csv", help="Input CT job CSV")
    parser.add_argument("--output-drr-root", default="data/processed/drr_pa_lat_256", help="Output root for DRR files")
    parser.add_argument("--report-csv", default="data/qc/drr_generation_report.csv", help="Output DRR report CSV")
    parser.add_argument("--resolution", nargs=2, type=int, default=[256, 256], metavar=("H", "W"), help="Output DRR resolution")
    parser.add_argument("--attenuation-scale", type=float, default=1.0, help="Exponential attenuation scale")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for quick run")
    parser.add_argument("--progress-every", type=int, default=25, help="Print progress every N jobs")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing DRR outputs")
    args = parser.parse_args()

    config = DRRConfig(
        output_resolution_hw=(args.resolution[0], args.resolution[1]),
        attenuation_scale=args.attenuation_scale,
    )

    results = process_drr_jobs(
        jobs_csv=ROOT / args.jobs_csv,
        output_drr_root=ROOT / args.output_drr_root,
        config=config,
        skip_existing=not args.overwrite,
        limit=args.limit,
        progress_every=args.progress_every,
    )
    write_drr_report(results, ROOT / args.report_csv)

    total = len(results)
    success = sum(1 for item in results if item.success)
    failed = total - success

    print(f"DRR report: {args.report_csv}")
    print(f"Jobs run: {total}")
    print(f"Success: {success}")
    print(f"Failed: {failed}")

    if failed > 0:
        failures = [item for item in results if not item.success][:5]
        print("Failure examples:")
        for item in failures:
            print(f"- {item.case_id}: {item.message}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
