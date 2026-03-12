from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import zoom


@dataclass
class DRRConfig:
    output_resolution_hw: Tuple[int, int] = (256, 256)
    attenuation_scale: float = 1.0


@dataclass
class DRRResult:
    case_id: str
    split: str
    input_ct_path: Path
    output_pa_path: Path
    output_lat_path: Path
    output_geometry_path: Path
    success: bool
    message: str
    pa_shape_hw: Optional[Tuple[int, int]] = None
    lat_shape_hw: Optional[Tuple[int, int]] = None


def _read_jobs_csv(jobs_csv: Path) -> List[Dict[str, str]]:
    with jobs_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _resize_2d(image: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    if image.ndim != 2:
        raise ValueError(f"Expected 2D image, got shape {image.shape}")
    h, w = image.shape
    target_h, target_w = target_hw
    if h == target_h and w == target_w:
        return image.astype(np.float32)

    zoom_h = target_h / float(h)
    zoom_w = target_w / float(w)
    resized = zoom(image, zoom=(zoom_h, zoom_w), order=1)
    return resized.astype(np.float32)


def _project_to_drr(volume_zyx: np.ndarray, axis: int, attenuation_scale: float) -> np.ndarray:
    if volume_zyx.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {volume_zyx.shape}")

    line_integral = np.sum(volume_zyx, axis=axis)
    intensity = np.exp(-attenuation_scale * line_integral)

    # Convert to absorption-like image (bright where attenuation is high)
    drr = 1.0 - intensity
    drr = np.clip(drr, 0.0, 1.0)
    return drr.astype(np.float32)


def generate_biplanar_drr(
    volume_zyx: np.ndarray,
    output_resolution_hw: Tuple[int, int],
    attenuation_scale: float,
) -> Tuple[np.ndarray, np.ndarray]:
    # PA: project along Y axis => detector plane (Z, X)
    drr_pa_zx = _project_to_drr(volume_zyx, axis=1, attenuation_scale=attenuation_scale)
    # LAT: project along X axis => detector plane (Z, Y)
    drr_lat_zy = _project_to_drr(volume_zyx, axis=2, attenuation_scale=attenuation_scale)

    drr_pa = _resize_2d(drr_pa_zx, output_resolution_hw)
    drr_lat = _resize_2d(drr_lat_zy, output_resolution_hw)
    return drr_pa, drr_lat


def _build_geometry(case_id: str, split: str, output_resolution_hw: Tuple[int, int]) -> Dict[str, object]:
    return {
        "case_id": case_id,
        "split": split,
        "views": ["PA", "LAT"],
        "angles_rad": [0.0, 1.57079632679],
        "projection_axes": {"PA": "sum_over_y", "LAT": "sum_over_x"},
        "detector_resolution_hw": [int(output_resolution_hw[0]), int(output_resolution_hw[1])],
        "model": "parallel_beam_approx",
    }


def process_drr_jobs(
    jobs_csv: Path,
    output_drr_root: Path,
    config: DRRConfig,
    skip_existing: bool = True,
    limit: Optional[int] = None,
    progress_every: int = 25,
) -> List[DRRResult]:
    rows = _read_jobs_csv(jobs_csv)
    if limit is not None and limit >= 0:
        rows = rows[:limit]

    total = len(rows)
    started = time.time()

    results: List[DRRResult] = []
    processed_count = 0
    skipped_count = 0
    failed_count = 0

    for idx, row in enumerate(rows, start=1):
        case_id = (row.get("case_id") or "").strip()
        split = (row.get("split") or "train").strip()
        input_ct_path = Path((row.get("output_ct_path") or "").strip())

        case_dir = output_drr_root / case_id
        output_pa_path = case_dir / "drr_pa.npy"
        output_lat_path = case_dir / "drr_lat.npy"
        output_geometry_path = case_dir / "geometry.json"

        if not case_id:
            result = DRRResult(
                case_id="",
                split=split,
                input_ct_path=input_ct_path,
                output_pa_path=output_pa_path,
                output_lat_path=output_lat_path,
                output_geometry_path=output_geometry_path,
                success=False,
                message="Missing case_id in jobs row",
            )
            results.append(result)
            failed_count += 1
            continue

        if skip_existing and output_pa_path.exists() and output_lat_path.exists() and output_geometry_path.exists():
            result = DRRResult(
                case_id=case_id,
                split=split,
                input_ct_path=input_ct_path,
                output_pa_path=output_pa_path,
                output_lat_path=output_lat_path,
                output_geometry_path=output_geometry_path,
                success=True,
                message="Skipped existing output",
            )
            results.append(result)
            skipped_count += 1
        else:
            try:
                if not input_ct_path.exists():
                    raise FileNotFoundError(f"Input CT not found: {input_ct_path}")

                volume = np.load(input_ct_path)
                drr_pa, drr_lat = generate_biplanar_drr(
                    volume_zyx=volume,
                    output_resolution_hw=config.output_resolution_hw,
                    attenuation_scale=config.attenuation_scale,
                )

                case_dir.mkdir(parents=True, exist_ok=True)
                np.save(output_pa_path, drr_pa)
                np.save(output_lat_path, drr_lat)
                output_geometry_path.write_text(
                    json.dumps(_build_geometry(case_id, split, config.output_resolution_hw), indent=2),
                    encoding="utf-8",
                )

                result = DRRResult(
                    case_id=case_id,
                    split=split,
                    input_ct_path=input_ct_path,
                    output_pa_path=output_pa_path,
                    output_lat_path=output_lat_path,
                    output_geometry_path=output_geometry_path,
                    success=True,
                    message="Processed",
                    pa_shape_hw=(int(drr_pa.shape[0]), int(drr_pa.shape[1])),
                    lat_shape_hw=(int(drr_lat.shape[0]), int(drr_lat.shape[1])),
                )
                results.append(result)
                processed_count += 1
            except Exception as exc:
                result = DRRResult(
                    case_id=case_id,
                    split=split,
                    input_ct_path=input_ct_path,
                    output_pa_path=output_pa_path,
                    output_lat_path=output_lat_path,
                    output_geometry_path=output_geometry_path,
                    success=False,
                    message=str(exc),
                )
                results.append(result)
                failed_count += 1

        should_log = progress_every > 0 and (idx % progress_every == 0 or idx == total)
        if should_log:
            elapsed = time.time() - started
            print(
                f"DRR Progress {idx}/{total} | processed={processed_count} skipped={skipped_count} failed={failed_count} elapsed_s={elapsed:.1f}",
                flush=True,
            )

    return results


def write_drr_report(results: List[DRRResult], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case_id",
                "split",
                "success",
                "message",
                "input_ct_path",
                "output_pa_path",
                "output_lat_path",
                "output_geometry_path",
                "pa_shape_hw",
                "lat_shape_hw",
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
                    "input_ct_path": str(item.input_ct_path),
                    "output_pa_path": str(item.output_pa_path),
                    "output_lat_path": str(item.output_lat_path),
                    "output_geometry_path": str(item.output_geometry_path),
                    "pa_shape_hw": str(item.pa_shape_hw),
                    "lat_shape_hw": str(item.lat_shape_hw),
                }
            )
