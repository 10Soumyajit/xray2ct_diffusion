import argparse
import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_XRAY_METADATA = ROOT / "data/real_paired/raw/dicom/manifest-1773309764310/metadata.csv"
DEFAULT_OUTPUT_MANIFEST = ROOT / "data/real_paired/index/paired_manifest.csv"
DEFAULT_OUTPUT_SUMMARY = ROOT / "data/real_paired/index/paired_manifest_summary.txt"
DEFAULT_OUTPUT_SPLITS = ROOT / "data/real_paired/index/splits"

SPLIT_RATIO = (0.70, 0.15, 0.15)  # train, val, test

REQUIRED_COLUMNS = {
    "Series UID",
    "Subject ID",
    "Modality",
    "Number of Images",
    "File Location",
}


@dataclass
class SeriesInfo:
    patient_id: str
    series_uid: str
    modality: str
    num_images: int
    file_location: str


def _safe_int(value: str) -> int:
    try:
        return int(value)
    except Exception:
        return 0


def _read_metadata(path: Path) -> List[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {path}")

    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise RuntimeError(f"Metadata CSV is empty: {path}")

    missing = REQUIRED_COLUMNS - set(rows[0].keys())
    if missing:
        raise RuntimeError(f"Metadata CSV missing required columns: {sorted(missing)}")

    return rows


def _rows_to_series(rows: Iterable[dict], allowed_modalities: Sequence[str]) -> Dict[str, List[SeriesInfo]]:
    allowed = {m.upper() for m in allowed_modalities}
    grouped: Dict[str, List[SeriesInfo]] = {}

    for row in rows:
        modality = (row.get("Modality") or "").strip().upper()
        if modality not in allowed:
            continue

        patient_id = (row.get("Subject ID") or "").strip()
        series_uid = (row.get("Series UID") or "").strip()
        if not patient_id or not series_uid:
            continue

        rec = SeriesInfo(
            patient_id=patient_id,
            series_uid=series_uid,
            modality=modality,
            num_images=_safe_int((row.get("Number of Images") or "").strip()),
            file_location=(row.get("File Location") or "").strip(),
        )
        grouped.setdefault(patient_id, []).append(rec)

    return grouped


def _pick_best_series(candidates: List[SeriesInfo]) -> Optional[SeriesInfo]:
    if not candidates:
        return None
    # Prefer series with largest image count as primary clinical candidate.
    return sorted(candidates, key=lambda r: r.num_images, reverse=True)[0]


def _split_ids(ids: List[str], seed: int, external_holdout_ratio: float = 0.0) -> Tuple[List[str], List[str], List[str], List[str]]:
    ids_copy = list(ids)
    random.Random(seed).shuffle(ids_copy)

    n = len(ids_copy)
    ext_ratio = max(0.0, min(0.5, float(external_holdout_ratio)))
    n_ext = int(n * ext_ratio)
    core_ids = ids_copy[: max(0, n - n_ext)]
    ext = sorted(ids_copy[max(0, n - n_ext):])

    core_n = len(core_ids)
    n_train = int(core_n * SPLIT_RATIO[0])
    n_val = int(core_n * SPLIT_RATIO[1])
    n_test = core_n - n_train - n_val

    train = sorted(core_ids[:n_train])
    val = sorted(core_ids[n_train:n_train + n_val])
    test = sorted(core_ids[n_train + n_val:n_train + n_val + n_test])
    return train, val, test, ext


def _write_splits(train: List[str], val: List[str], test: List[str], ext: List[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_ids.txt").write_text("\n".join(train) + ("\n" if train else ""), encoding="utf-8")
    (out_dir / "val_ids.txt").write_text("\n".join(val) + ("\n" if val else ""), encoding="utf-8")
    (out_dir / "test_ids.txt").write_text("\n".join(test) + ("\n" if test else ""), encoding="utf-8")
    (out_dir / "ext_ids.txt").write_text("\n".join(ext) + ("\n" if ext else ""), encoding="utf-8")


def build_manifest(
    xray_rows: List[dict],
    ct_rows: List[dict],
    out_manifest: Path,
    out_summary: Path,
    out_splits_dir: Path,
    seed: int,
    external_holdout_ratio: float,
) -> None:
    xray_by_patient = _rows_to_series(xray_rows, allowed_modalities=["DX", "CR"])
    ct_by_patient = _rows_to_series(ct_rows, allowed_modalities=["CT"])

    all_patient_ids = sorted(set(xray_by_patient.keys()) | set(ct_by_patient.keys()))

    ready_ids: List[str] = []
    row_dicts: List[dict] = []

    for patient_id in all_patient_ids:
        xr_candidates = xray_by_patient.get(patient_id, [])
        ct_candidates = ct_by_patient.get(patient_id, [])

        best_xr = _pick_best_series(xr_candidates)
        best_ct = _pick_best_series(ct_candidates)

        has_xray = best_xr is not None
        has_ct = best_ct is not None
        ready = has_xray and has_ct
        if ready:
            ready_ids.append(patient_id)

        issue = ""
        if not has_ct and has_xray:
            issue = "missing_ct"
        elif has_ct and not has_xray:
            issue = "missing_xray"
        elif not has_ct and not has_xray:
            issue = "missing_ct_and_xray"

        xray_modalities = sorted({s.modality for s in xr_candidates})

        row_dicts.append(
            {
                "patient_id": patient_id,
                "xray_series_count": len(xr_candidates),
                "ct_series_count": len(ct_candidates),
                "xray_modalities": "|".join(xray_modalities),
                "has_xray": str(has_xray),
                "has_ct": str(has_ct),
                "ready_for_pairing": str(ready),
                "issue": issue,
                "selected_xray_series_uid": best_xr.series_uid if best_xr else "",
                "selected_xray_modality": best_xr.modality if best_xr else "",
                "selected_xray_num_images": best_xr.num_images if best_xr else 0,
                "selected_xray_file_location": best_xr.file_location if best_xr else "",
                "selected_ct_series_uid": best_ct.series_uid if best_ct else "",
                "selected_ct_num_images": best_ct.num_images if best_ct else 0,
                "selected_ct_file_location": best_ct.file_location if best_ct else "",
                "split": "",
            }
        )

    train_ids, val_ids, test_ids, ext_ids = _split_ids(ready_ids, seed=seed, external_holdout_ratio=external_holdout_ratio)
    split_by_patient = {pid: "train" for pid in train_ids}
    split_by_patient.update({pid: "val" for pid in val_ids})
    split_by_patient.update({pid: "test" for pid in test_ids})
    split_by_patient.update({pid: "ext" for pid in ext_ids})

    for row in row_dicts:
        row["split"] = split_by_patient.get(row["patient_id"], "")

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with out_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "patient_id",
                "xray_series_count",
                "ct_series_count",
                "xray_modalities",
                "has_xray",
                "has_ct",
                "ready_for_pairing",
                "issue",
                "selected_xray_series_uid",
                "selected_xray_modality",
                "selected_xray_num_images",
                "selected_xray_file_location",
                "selected_ct_series_uid",
                "selected_ct_num_images",
                "selected_ct_file_location",
                "split",
            ],
        )
        writer.writeheader()
        for row in row_dicts:
            writer.writerow(row)

    _write_splits(train_ids, val_ids, test_ids, ext_ids, out_splits_dir)

    out_summary.parent.mkdir(parents=True, exist_ok=True)
    summary_lines = [
        f"patients_total={len(all_patient_ids)}",
        f"patients_ready_for_pairing={len(ready_ids)}",
        f"patients_missing_ct={sum(1 for r in row_dicts if r['issue'] == 'missing_ct')}",
        f"patients_missing_xray={sum(1 for r in row_dicts if r['issue'] == 'missing_xray')}",
        f"patients_with_dx_or_cr={sum(1 for r in row_dicts if r['has_xray'] == 'True')}",
        f"patients_with_ct={sum(1 for r in row_dicts if r['has_ct'] == 'True')}",
        f"split_train={len(train_ids)}",
        f"split_val={len(val_ids)}",
        f"split_test={len(test_ids)}",
        f"split_ext={len(ext_ids)}",
    ]
    out_summary.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a patient-level real paired manifest by joining X-ray and CT metadata CSVs."
    )
    parser.add_argument(
        "--xray-metadata",
        type=Path,
        default=DEFAULT_XRAY_METADATA,
        help="Path to metadata CSV containing DX/CR series.",
    )
    parser.add_argument(
        "--ct-metadata",
        type=Path,
        default=None,
        help="Path to metadata CSV containing CT series. If omitted, CT is searched in xray metadata file.",
    )
    parser.add_argument(
        "--out-manifest",
        type=Path,
        default=DEFAULT_OUTPUT_MANIFEST,
        help="Output CSV path for joined paired manifest.",
    )
    parser.add_argument(
        "--out-summary",
        type=Path,
        default=DEFAULT_OUTPUT_SUMMARY,
        help="Output path for compact summary text.",
    )
    parser.add_argument(
        "--out-splits-dir",
        type=Path,
        default=DEFAULT_OUTPUT_SPLITS,
        help="Output directory for train/val/test patient ID files.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for split generation.",
    )
    parser.add_argument(
        "--external-holdout-ratio",
        type=float,
        default=0.0,
        help="Fraction of ready paired IDs to reserve as ext holdout split.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    xray_rows = _read_metadata(args.xray_metadata)

    if args.ct_metadata is None:
        ct_rows = xray_rows
    else:
        ct_rows = _read_metadata(args.ct_metadata)

    build_manifest(
        xray_rows=xray_rows,
        ct_rows=ct_rows,
        out_manifest=args.out_manifest,
        out_summary=args.out_summary,
        out_splits_dir=args.out_splits_dir,
        seed=args.seed,
        external_holdout_ratio=args.external_holdout_ratio,
    )

    print("Built real paired manifest.")
    print(f"Manifest: {args.out_manifest}")
    print(f"Summary: {args.out_summary}")
    print(f"Splits dir: {args.out_splits_dir}")


if __name__ == "__main__":
    main()
