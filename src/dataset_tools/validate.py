from pathlib import Path
from collections import Counter
from typing import List, Tuple

from .io_utils import read_csv_rows
from .schema import REQUIRED_MANIFEST_COLUMNS, VALID_SPLITS


def _check_required_columns(header: List[str]) -> List[str]:
    missing = [col for col in REQUIRED_MANIFEST_COLUMNS if col not in header]
    return missing


def validate_manifest(manifest_path: Path) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not manifest_path.exists():
        return False, [f"Manifest not found: {manifest_path}"]

    rows = read_csv_rows(manifest_path)
    if not rows:
        return False, ["Manifest is empty."]

    header = list(rows[0].keys())
    missing = _check_required_columns(header)
    if missing:
        errors.append(f"Missing required columns: {missing}")
        return False, errors

    case_ids = []
    for idx, row in enumerate(rows, start=2):
        case_id = row["case_id"].strip()
        if not case_id:
            errors.append(f"Row {idx}: empty case_id")
        case_ids.append(case_id)

        split = row["split"].strip().lower()
        if split not in VALID_SPLITS:
            errors.append(f"Row {idx}: invalid split '{split}'")

        qc_pass = row["qc_pass"].strip()
        if qc_pass not in {"0", "1"}:
            errors.append(f"Row {idx}: qc_pass must be 0 or 1")

    duplicate_ids = [cid for cid, count in Counter(case_ids).items() if cid and count > 1]
    if duplicate_ids:
        errors.append(f"Duplicate case_id values: {duplicate_ids}")

    return len(errors) == 0, errors


def validate_splits(manifest_path: Path) -> Tuple[bool, List[str]]:
    ok, errors = validate_manifest(manifest_path)
    if not ok:
        return False, errors

    rows = read_csv_rows(manifest_path)
    split_counts = Counter(row["split"].strip().lower() for row in rows)

    out: List[str] = []
    for split in sorted(VALID_SPLITS):
        out.append(f"{split}: {split_counts.get(split, 0)}")

    if split_counts.get("train", 0) == 0:
        errors.append("No train samples found.")
    if split_counts.get("val", 0) == 0:
        errors.append("No val samples found.")
    if split_counts.get("test", 0) == 0:
        errors.append("No test samples found.")

    if errors:
        return False, errors + out
    return True, out
