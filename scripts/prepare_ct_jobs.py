from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocess.planning import build_ct_jobs, write_jobs_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CT preprocessing job list from current index + metadata")
    parser.add_argument("--raw-series", default="data/index/raw_series.csv", help="Path to curated raw_series.csv")
    parser.add_argument("--metadata", default="data/raw/lidc_dicoms/manifest-1772444470390/metadata.csv", help="Path to TCIA metadata.csv")
    parser.add_argument("--split-dir", default="data/splits", help="Directory containing train/val/test id files")
    parser.add_argument("--raw-root", default="data/raw/lidc_dicoms/manifest-1772444470390", help="Root directory that contains LIDC-IDRI folder")
    parser.add_argument("--output-ct-root", default="data/processed/ct_1p5mm", help="Output root for processed CT volumes")
    parser.add_argument("--jobs-out", default="data/index/ct_preprocess_jobs.csv", help="Output CSV for planned jobs")
    parser.add_argument("--only-split", choices=["train", "val", "test", "ext"], default=None, help="Optional split filter")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of jobs")
    args = parser.parse_args()

    jobs = build_ct_jobs(
        raw_series_csv=ROOT / args.raw_series,
        metadata_csv=ROOT / args.metadata,
        split_dir=ROOT / args.split_dir,
        output_ct_root=ROOT / args.output_ct_root,
        raw_root=ROOT / args.raw_root,
        only_split=args.only_split,
        limit=args.limit,
    )
    write_jobs_csv(jobs, ROOT / args.jobs_out)

    total = len(jobs)
    existing = sum(1 for job in jobs if job.source_exists)
    missing = total - existing
    print(f"CT job plan generated: {args.jobs_out}")
    print(f"Total jobs: {total}")
    print(f"Source paths found: {existing}")
    print(f"Source paths missing: {missing}")

    if total == 0:
        raise SystemExit("No jobs were generated. Check input files and filters.")


if __name__ == "__main__":
    main()
