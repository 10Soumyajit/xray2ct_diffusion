from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pydicom
from scipy.ndimage import zoom


@dataclass
class PreprocessConfig:
    target_spacing_zyx: Tuple[float, float, float] = (1.5, 1.5, 1.5)
    hu_clip: Tuple[float, float] = (-1000.0, 400.0)
    normalize: bool = True


@dataclass
class PreprocessResult:
    case_id: str
    split: str
    source_series_path: Path
    output_ct_path: Path
    output_meta_path: Path
    success: bool
    message: str
    original_shape_zyx: Optional[Tuple[int, int, int]] = None
    processed_shape_zyx: Optional[Tuple[int, int, int]] = None
    original_spacing_zyx: Optional[Tuple[float, float, float]] = None
    processed_spacing_zyx: Optional[Tuple[float, float, float]] = None


class CTPreprocessError(RuntimeError):
    pass


def _read_jobs_csv(jobs_csv: Path) -> List[Dict[str, str]]:
    with jobs_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _dicom_sort_key(ds: pydicom.Dataset) -> float:
    image_position = getattr(ds, "ImagePositionPatient", None)
    if image_position is not None and len(image_position) >= 3:
        try:
            return float(image_position[2])
        except Exception:
            pass
    instance_number = getattr(ds, "InstanceNumber", None)
    if instance_number is not None:
        try:
            return float(instance_number)
        except Exception:
            pass
    return 0.0


def _safe_float(value: object, default: float) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _load_dicom_series(series_path: Path) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    if not series_path.exists():
        raise CTPreprocessError(f"Series path not found: {series_path}")

    files = [p for p in series_path.rglob("*") if p.is_file()]
    if not files:
        raise CTPreprocessError(f"No files found in series path: {series_path}")

    slices: List[pydicom.Dataset] = []
    for file_path in files:
        try:
            ds = pydicom.dcmread(str(file_path), force=True)
            if hasattr(ds, "PixelData"):
                slices.append(ds)
        except Exception:
            continue

    if len(slices) < 2:
        raise CTPreprocessError(f"Not enough readable DICOM slices in {series_path}; found {len(slices)}")

    slices.sort(key=_dicom_sort_key)

    first = slices[0]
    pixel_spacing = getattr(first, "PixelSpacing", [1.0, 1.0])
    spacing_y = _safe_float(pixel_spacing[0], 1.0)
    spacing_x = _safe_float(pixel_spacing[1], 1.0)

    z_spacing = _safe_float(getattr(first, "SliceThickness", 0.0), 0.0)
    if z_spacing <= 0 and len(slices) >= 2:
        z0 = _dicom_sort_key(slices[0])
        z1 = _dicom_sort_key(slices[1])
        z_spacing = abs(z1 - z0)
    if z_spacing <= 0:
        z_spacing = 1.0

    volume_slices: List[np.ndarray] = []
    for ds in slices:
        raw = ds.pixel_array.astype(np.float32)
        slope = _safe_float(getattr(ds, "RescaleSlope", 1.0), 1.0)
        intercept = _safe_float(getattr(ds, "RescaleIntercept", 0.0), 0.0)
        hu = raw * slope + intercept
        volume_slices.append(hu)

    volume_zyx = np.stack(volume_slices, axis=0).astype(np.float32)
    spacing_zyx = (float(z_spacing), float(spacing_y), float(spacing_x))
    return volume_zyx, spacing_zyx


def resample_volume_zyx(
    volume_zyx: np.ndarray,
    source_spacing_zyx: Tuple[float, float, float],
    target_spacing_zyx: Tuple[float, float, float],
) -> np.ndarray:
    zoom_factors = [source_spacing_zyx[i] / target_spacing_zyx[i] for i in range(3)]
    resampled = zoom(volume_zyx, zoom=zoom_factors, order=1)
    return resampled.astype(np.float32)


def clip_and_normalize_hu(
    volume_zyx: np.ndarray,
    hu_clip: Tuple[float, float],
    normalize: bool = True,
) -> np.ndarray:
    clipped = np.clip(volume_zyx, hu_clip[0], hu_clip[1]).astype(np.float32)
    if not normalize:
        return clipped
    denom = hu_clip[1] - hu_clip[0]
    if denom <= 0:
        raise CTPreprocessError(f"Invalid HU clip range: {hu_clip}")
    normalized = (clipped - hu_clip[0]) / denom
    return normalized.astype(np.float32)


def process_one_job(job: Dict[str, str], config: PreprocessConfig, dry_run: bool = False, skip_existing: bool = True) -> PreprocessResult:
    case_id = (job.get("case_id") or "").strip()
    split = (job.get("split") or "train").strip()
    series_path = Path((job.get("series_path") or "").strip())
    output_ct_path = Path((job.get("output_ct_path") or "").strip())
    output_meta_path = output_ct_path.parent / "meta.json"

    if not case_id:
        return PreprocessResult(
            case_id="",
            split=split,
            source_series_path=series_path,
            output_ct_path=output_ct_path,
            output_meta_path=output_meta_path,
            success=False,
            message="Missing case_id in job row",
        )

    if skip_existing and output_ct_path.exists() and not dry_run:
        return PreprocessResult(
            case_id=case_id,
            split=split,
            source_series_path=series_path,
            output_ct_path=output_ct_path,
            output_meta_path=output_meta_path,
            success=True,
            message="Skipped existing output",
        )

    try:
        volume, source_spacing = _load_dicom_series(series_path)
        resampled = resample_volume_zyx(volume, source_spacing, config.target_spacing_zyx)
        processed = clip_and_normalize_hu(resampled, config.hu_clip, normalize=config.normalize)

        if not dry_run:
            output_ct_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(output_ct_path, processed)
            metadata = {
                "case_id": case_id,
                "split": split,
                "source_series_path": str(series_path),
                "source_spacing_zyx": list(source_spacing),
                "target_spacing_zyx": list(config.target_spacing_zyx),
                "source_shape_zyx": list(volume.shape),
                "processed_shape_zyx": list(processed.shape),
                "hu_clip": list(config.hu_clip),
                "normalized": bool(config.normalize),
            }
            output_meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        return PreprocessResult(
            case_id=case_id,
            split=split,
            source_series_path=series_path,
            output_ct_path=output_ct_path,
            output_meta_path=output_meta_path,
            success=True,
            message="Processed" if not dry_run else "Dry-run success",
            original_shape_zyx=tuple(int(x) for x in volume.shape),
            processed_shape_zyx=tuple(int(x) for x in processed.shape),
            original_spacing_zyx=source_spacing,
            processed_spacing_zyx=config.target_spacing_zyx,
        )
    except Exception as exc:
        return PreprocessResult(
            case_id=case_id,
            split=split,
            source_series_path=series_path,
            output_ct_path=output_ct_path,
            output_meta_path=output_meta_path,
            success=False,
            message=str(exc),
        )


def process_jobs(
    jobs_csv: Path,
    config: PreprocessConfig,
    dry_run: bool = False,
    skip_existing: bool = True,
    limit: Optional[int] = None,
    progress_every: int = 25,
) -> List[PreprocessResult]:
    rows = _read_jobs_csv(jobs_csv)
    if limit is not None and limit >= 0:
        rows = rows[:limit]

    total = len(rows)
    started = time.time()

    results: List[PreprocessResult] = []
    processed_count = 0
    skipped_count = 0
    failed_count = 0

    for idx, row in enumerate(rows, start=1):
        result = process_one_job(row, config=config, dry_run=dry_run, skip_existing=skip_existing)
        results.append(result)

        if result.success:
            if result.message == "Skipped existing output":
                skipped_count += 1
            else:
                processed_count += 1
        else:
            failed_count += 1

        should_log = progress_every > 0 and (idx % progress_every == 0 or idx == total)
        if should_log:
            elapsed = time.time() - started
            print(
                f"Progress {idx}/{total} | processed={processed_count} skipped={skipped_count} failed={failed_count} elapsed_s={elapsed:.1f}",
                flush=True,
            )

    return results


def write_preprocess_report(results: List[PreprocessResult], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case_id",
                "split",
                "success",
                "message",
                "source_series_path",
                "output_ct_path",
                "output_meta_path",
                "original_shape_zyx",
                "processed_shape_zyx",
                "original_spacing_zyx",
                "processed_spacing_zyx",
            ],
        )
        writer.writeheader()
        for item in results:
            writer.writerow(
                {
                    "case_id": item.case_id,
                    "split": item.split,
                    "success": "1" if item.success else "0",
                    "message": item.message,
                    "source_series_path": str(item.source_series_path),
                    "output_ct_path": str(item.output_ct_path),
                    "output_meta_path": str(item.output_meta_path),
                    "original_shape_zyx": str(item.original_shape_zyx),
                    "processed_shape_zyx": str(item.processed_shape_zyx),
                    "original_spacing_zyx": str(item.original_spacing_zyx),
                    "processed_spacing_zyx": str(item.processed_spacing_zyx),
                }
            )
