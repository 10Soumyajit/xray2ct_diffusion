import csv
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
METADATA_PATH = ROOT / "data/raw/lidc_dicoms/manifest-1772444470390/metadata.csv"
LIDC_ROOT = ROOT / "data/raw/lidc_dicoms/manifest-1772444470390/LIDC-IDRI"
INDEX_DIR = ROOT / "data/index"
SPLITS_DIR = ROOT / "data/splits"

RANDOM_SEED = 42
SPLIT_RATIO = (0.70, 0.15, 0.15)  # train, val, test


@dataclass
class SeriesRecord:
    patient_id: str
    study_uid: str
    series_uid: str
    modality: str
    n_images: int
    file_location: str


REQUIRED_COLUMNS = {
    "Series UID",
    "Subject ID",
    "Study UID",
    "Modality",
    "Number of Images",
    "File Location",
}


def _safe_int(value: str) -> int:
    try:
        return int(value)
    except Exception:
        return 0


def _read_metadata_rows(path: Path) -> List[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"Metadata CSV is empty: {path}")
    missing = REQUIRED_COLUMNS - set(rows[0].keys())
    if missing:
        raise RuntimeError(f"Metadata CSV missing required columns: {sorted(missing)}")
    return rows


def _select_best_ct_series(rows: List[dict]) -> Tuple[List[SeriesRecord], List[Tuple[str, str, str]]]:
    grouped: Dict[str, List[SeriesRecord]] = {}
    for row in rows:
        if (row.get("Modality") or "").strip().upper() != "CT":
            continue

        patient_id = (row.get("Subject ID") or "").strip()
        if not patient_id:
            continue

        rec = SeriesRecord(
            patient_id=patient_id,
            study_uid=(row.get("Study UID") or "").strip(),
            series_uid=(row.get("Series UID") or "").strip(),
            modality="CT",
            n_images=_safe_int((row.get("Number of Images") or "").strip()),
            file_location=(row.get("File Location") or "").strip(),
        )
        grouped.setdefault(patient_id, []).append(rec)

    selected: List[SeriesRecord] = []
    rejected: List[Tuple[str, str, str]] = []  # patient_id, series_uid, reason

    for patient_id, records in grouped.items():
        # Prefer the series with the highest Number of Images as main diagnostic volume.
        ordered = sorted(records, key=lambda r: r.n_images, reverse=True)
        selected.append(ordered[0])
        for rec in ordered[1:]:
            rejected.append((patient_id, rec.series_uid, "non_primary_series_selected_by_max_images"))

    selected.sort(key=lambda r: r.patient_id)
    return selected, rejected


def _split_patients(patient_ids: List[str]) -> Tuple[List[str], List[str], List[str]]:
    ids = list(patient_ids)
    random.Random(RANDOM_SEED).shuffle(ids)

    n = len(ids)
    n_train = int(n * SPLIT_RATIO[0])
    n_val = int(n * SPLIT_RATIO[1])
    n_test = n - n_train - n_val

    train_ids = sorted(ids[:n_train])
    val_ids = sorted(ids[n_train:n_train + n_val])
    test_ids = sorted(ids[n_train + n_val:n_train + n_val + n_test])
    return train_ids, val_ids, test_ids


def _write_raw_series(selected: List[SeriesRecord], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "patient_id",
                "study_uid",
                "series_uid",
                "modality",
                "n_slices",
                "slice_thickness",
                "pixel_spacing",
                "kernel",
                "kvp",
                "source_dataset",
            ],
        )
        writer.writeheader()
        for rec in selected:
            writer.writerow(
                {
                    "patient_id": rec.patient_id,
                    "study_uid": rec.study_uid,
                    "series_uid": rec.series_uid,
                    "modality": rec.modality,
                    "n_slices": rec.n_images,
                    "slice_thickness": "",
                    "pixel_spacing": "",
                    "kernel": "",
                    "kvp": "",
                    "source_dataset": "lidc",
                }
            )


def _write_rejected_series(rejected: List[Tuple[str, str, str]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["patient_id", "study_uid", "series_uid", "reason"])
        writer.writeheader()
        for patient_id, series_uid, reason in sorted(rejected):
            writer.writerow(
                {
                    "patient_id": patient_id,
                    "study_uid": "",
                    "series_uid": series_uid,
                    "reason": reason,
                }
            )


def _write_manifest(selected: List[SeriesRecord], train_ids: List[str], val_ids: List[str], test_ids: List[str], out_path: Path) -> None:
    train = set(train_ids)
    val = set(val_ids)
    test = set(test_ids)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case_id",
                "ct_path",
                "drr_pa_path",
                "drr_lat_path",
                "geometry_path",
                "dataset",
                "split",
                "qc_pass",
            ],
        )
        writer.writeheader()

        for rec in selected:
            case_id = rec.patient_id
            if case_id in train:
                split = "train"
            elif case_id in val:
                split = "val"
            elif case_id in test:
                split = "test"
            else:
                split = "train"

            writer.writerow(
                {
                    "case_id": case_id,
                    "ct_path": f"data/processed/ct_1p5mm/{case_id}/ct.npy",
                    "drr_pa_path": f"data/processed/drr_pa_lat_256/{case_id}/drr_pa.npy",
                    "drr_lat_path": f"data/processed/drr_pa_lat_256/{case_id}/drr_lat.npy",
                    "geometry_path": f"data/processed/drr_pa_lat_256/{case_id}/geometry.json",
                    "dataset": "lidc",
                    "split": split,
                    "qc_pass": "0",
                }
            )


def _write_split_files(train_ids: List[str], val_ids: List[str], test_ids: List[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_ids.txt").write_text("\n".join(train_ids) + "\n", encoding="utf-8")
    (out_dir / "val_ids.txt").write_text("\n".join(val_ids) + "\n", encoding="utf-8")
    (out_dir / "test_ids.txt").write_text("\n".join(test_ids) + "\n", encoding="utf-8")
    (out_dir / "ext_ids.txt").write_text("", encoding="utf-8")


def _find_metadata_missing_folders(selected: List[SeriesRecord], lidc_root: Path) -> List[str]:
    folders = sorted([p.name for p in lidc_root.iterdir() if p.is_dir()])
    selected_set = {s.patient_id for s in selected}
    return [name for name in folders if name not in selected_set]


def main() -> None:
    rows = _read_metadata_rows(METADATA_PATH)
    selected, rejected = _select_best_ct_series(rows)

    patient_ids = [s.patient_id for s in selected]
    train_ids, val_ids, test_ids = _split_patients(patient_ids)

    _write_raw_series(selected, INDEX_DIR / "raw_series.csv")
    _write_rejected_series(rejected, INDEX_DIR / "rejected_series.csv")
    _write_manifest(selected, train_ids, val_ids, test_ids, INDEX_DIR / "manifest.csv")
    _write_split_files(train_ids, val_ids, test_ids, SPLITS_DIR)

    extras = _find_metadata_missing_folders(selected, LIDC_ROOT)

    print("Curated index generation complete.")
    print(f"Selected CT patients: {len(selected)}")
    print(f"Rejected extra CT series: {len(rejected)}")
    print(f"Split counts: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
    print(f"Folders present but not in selected metadata list: {len(extras)}")
    if extras:
        print("Extra folders:", ", ".join(extras))


if __name__ == "__main__":
    main()
