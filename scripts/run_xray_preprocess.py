from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocess.xray_preprocess import XrayConfig, process_xray_jobs, write_xray_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess real DX/CR DICOM into PA/LAT NPY conditioning inputs")
    parser.add_argument("--paired-manifest", default="data/real_paired/index/paired_manifest.csv")
    parser.add_argument("--raw-dicom-root", default="data/real_paired/raw/dicom/manifest-1773309764310")
    parser.add_argument("--output-xray-root", default="data/processed/real_xray_pa_lat_256")
    parser.add_argument("--report-csv", default="data/qc/real_xray_preprocess_report.csv")
    parser.add_argument("--resolution", nargs=2, type=int, default=[256, 256], metavar=("H", "W"))
    parser.add_argument("--p-low", type=float, default=1.0, help="Low percentile for robust normalization")
    parser.add_argument("--p-high", type=float, default=99.0, help="High percentile for robust normalization")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = XrayConfig(
        output_resolution_hw=(int(args.resolution[0]), int(args.resolution[1])),
        p_low=float(args.p_low),
        p_high=float(args.p_high),
    )

    results = process_xray_jobs(
        paired_manifest_csv=ROOT / args.paired_manifest,
        raw_dicom_root=ROOT / args.raw_dicom_root,
        output_xray_root=ROOT / args.output_xray_root,
        config=cfg,
        skip_existing=not args.overwrite,
        limit=args.limit,
        progress_every=args.progress_every,
    )
    write_xray_report(results, ROOT / args.report_csv)

    total = len(results)
    success = sum(1 for item in results if item.success)
    failed = total - success

    print(f"Xray report: {args.report_csv}")
    print(f"Jobs run: {total}")
    print(f"Success: {success}")
    print(f"Failed: {failed}")

    if failed > 0:
        examples = [item for item in results if not item.success][:5]
        print("Failure examples:")
        for item in examples:
            print(f"- {item.case_id}: {item.message}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
