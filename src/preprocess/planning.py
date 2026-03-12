from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional


@dataclass
class CTJob:
    case_id: str
    split: str
    series_uid: str
    series_path: Path
    output_ct_path: Path
    source_exists: bool


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _load_split_map(split_dir: Path) -> Dict[str, str]:
    split_map: Dict[str, str] = {}
    for split_name, fname in (("train", "train_ids.txt"), ("val", "val_ids.txt"), ("test", "test_ids.txt"), ("ext", "ext_ids.txt")):
        fpath = split_dir / fname
        if not fpath.exists():
            continue
        ids = [line.strip() for line in fpath.read_text(encoding="utf-8").splitlines() if line.strip()]
        for case_id in ids:
            split_map[case_id] = split_name
    return split_map


def _file_location_by_series_uid(metadata_rows: Iterable[Dict[str, str]]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for row in metadata_rows:
        series_uid = (row.get("Series UID") or "").strip()
        file_location = (row.get("File Location") or "").strip()
        if series_uid and file_location and series_uid not in mapping:
            mapping[series_uid] = file_location
    return mapping


def _normalize_file_location(file_location: str) -> str:
    value = file_location.replace("\\", "/").strip()
    while value.startswith("./"):
        value = value[2:]
    return value


def build_ct_jobs(
    raw_series_csv: Path,
    metadata_csv: Path,
    split_dir: Path,
    output_ct_root: Path,
    raw_root: Path,
    only_split: Optional[str] = None,
    limit: Optional[int] = None,
) -> List[CTJob]:
    raw_rows = _read_csv(raw_series_csv)
    metadata_rows = _read_csv(metadata_csv)
    split_map = _load_split_map(split_dir)
    location_map = _file_location_by_series_uid(metadata_rows)

    jobs: List[CTJob] = []
    for row in raw_rows:
        case_id = (row.get("patient_id") or "").strip()
        series_uid = (row.get("series_uid") or "").strip()
        if not case_id or not series_uid:
            continue

        split = split_map.get(case_id, "train")
        if only_split and split != only_split:
            continue

        file_location = location_map.get(series_uid, "")
        relative_path = _normalize_file_location(file_location)
        series_path = raw_root / relative_path if relative_path else raw_root / case_id
        output_ct_path = output_ct_root / case_id / "ct.npy"

        jobs.append(
            CTJob(
                case_id=case_id,
                split=split,
                series_uid=series_uid,
                series_path=series_path,
                output_ct_path=output_ct_path,
                source_exists=series_path.exists(),
            )
        )

    jobs.sort(key=lambda j: j.case_id)
    if limit is not None and limit >= 0:
        jobs = jobs[:limit]
    return jobs


def write_jobs_csv(jobs: List[CTJob], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case_id",
                "split",
                "series_uid",
                "series_path",
                "output_ct_path",
                "source_exists",
            ],
        )
        writer.writeheader()
        for job in jobs:
            writer.writerow(
                {
                    "case_id": job.case_id,
                    "split": job.split,
                    "series_uid": job.series_uid,
                    "series_path": str(job.series_path),
                    "output_ct_path": str(job.output_ct_path),
                    "source_exists": "1" if job.source_exists else "0",
                }
            )
