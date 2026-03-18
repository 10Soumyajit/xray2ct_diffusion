from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build training manifest from paired real-data manifest")
    parser.add_argument(
        "--paired-manifest",
        default="data/real_paired/index/paired_manifest.csv",
        help="Input paired manifest CSV with ready_for_pairing and split columns",
    )
    parser.add_argument(
        "--output-manifest",
        default="data/real_paired/index/manifest_real_paired.csv",
        help="Output manifest CSV in training format",
    )
    parser.add_argument(
        "--ct-root",
        default="data/processed/ct_1p5mm",
        help="Root directory containing per-case ct.npy",
    )
    parser.add_argument(
        "--drr-root",
        default="data/processed/drr_pa_lat_256",
        help="Root directory containing per-case DRR files",
    )
    parser.add_argument(
        "--xray-root",
        default="data/processed/real_xray_pa_lat_256",
        help="Root directory containing preprocessed real X-ray PA/LAT files",
    )
    parser.add_argument(
        "--dataset-name",
        default="lidc_real_pair",
        help="Dataset label value to write into manifest",
    )
    parser.add_argument(
        "--require-existing",
        action="store_true",
        help="Only keep rows where ct/drr/geometry files exist",
    )
    return parser.parse_args()


def _exists(root: Path, rel_path: str) -> bool:
    return (root / rel_path).exists()


def main() -> None:
    args = parse_args()

    paired_manifest = ROOT / args.paired_manifest
    output_manifest = ROOT / args.output_manifest

    rows_out: list[dict[str, str]] = []

    with paired_manifest.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        if (row.get("ready_for_pairing") or "").strip() != "True":
            continue

        case_id = (row.get("patient_id") or "").strip()
        split = (row.get("split") or "").strip()
        if not case_id or not split:
            continue

        ct_rel = f"{args.ct_root.rstrip('/')}/{case_id}/ct.npy"
        pa_rel = f"{args.drr_root.rstrip('/')}/{case_id}/drr_pa.npy"
        lat_rel = f"{args.drr_root.rstrip('/')}/{case_id}/drr_lat.npy"
        geom_rel = f"{args.drr_root.rstrip('/')}/{case_id}/geometry.json"
        xray_pa_rel = f"{args.xray_root.rstrip('/')}/{case_id}/xray_pa.npy"
        xray_lat_rel = f"{args.xray_root.rstrip('/')}/{case_id}/xray_lat.npy"
        xray_geom_rel = f"{args.xray_root.rstrip('/')}/{case_id}/geometry.json"

        use_xray = _exists(ROOT, xray_pa_rel) and _exists(ROOT, xray_lat_rel)

        cond_pa_rel = xray_pa_rel if use_xray else pa_rel
        cond_lat_rel = xray_lat_rel if use_xray else lat_rel
        cond_geom_rel = xray_geom_rel if _exists(ROOT, xray_geom_rel) else geom_rel

        if args.require_existing:
            if not _exists(ROOT, ct_rel):
                continue
            if not _exists(ROOT, cond_pa_rel):
                continue
            if not _exists(ROOT, cond_lat_rel):
                continue
            if not _exists(ROOT, cond_geom_rel):
                continue

        rows_out.append(
            {
                "case_id": case_id,
                "ct_path": ct_rel,
                "drr_pa_path": cond_pa_rel,
                "drr_lat_path": cond_lat_rel,
                "xray_pa_path": xray_pa_rel,
                "xray_lat_path": xray_lat_rel,
                "conditioning_source": "real_xray" if use_xray else "drr",
                "geometry_path": cond_geom_rel,
                "dataset": args.dataset_name,
                "split": split,
                "qc_pass": "1",
            }
        )

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "case_id",
                "ct_path",
                "drr_pa_path",
                "drr_lat_path",
                "xray_pa_path",
                "xray_lat_path",
                "conditioning_source",
                "geometry_path",
                "dataset",
                "split",
                "qc_pass",
            ],
        )
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"WROTE={output_manifest}")
    print(f"ROWS={len(rows_out)}")


if __name__ == "__main__":
    main()
