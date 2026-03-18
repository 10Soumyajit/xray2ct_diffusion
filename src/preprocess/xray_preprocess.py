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
class XrayConfig:
    output_resolution_hw: Tuple[int, int] = (256, 256)
    p_low: float = 1.0
    p_high: float = 99.0


@dataclass
class XrayResult:
    case_id: str
    split: str
    series_dir: Path
    output_pa_path: Path
    output_lat_path: Path
    output_geometry_path: Path
    success: bool
    message: str
    pa_source: str = ""
    lat_source: str = ""


def _read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _normalize_rel_path(path_text: str) -> str:
    value = (path_text or "").strip()
    value = value.replace("\\", "/")
    if value.startswith("./"):
        value = value[2:]
    if value.startswith("."):
        value = value[1:]
    return value.lstrip("/")


def _resize_2d(image: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    h, w = image.shape
    target_h, target_w = target_hw
    if (h, w) == (target_h, target_w):
        return image.astype(np.float32)
    zh = target_h / float(h)
    zw = target_w / float(w)
    return zoom(image, zoom=(zh, zw), order=1).astype(np.float32)


def _normalize_intensity(image: np.ndarray, p_low: float, p_high: float) -> np.ndarray:
    low = float(np.percentile(image, p_low))
    high = float(np.percentile(image, p_high))
    if high <= low:
        high = low + 1e-6
    out = (image - low) / (high - low)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _load_dicom_image(path: Path, cfg: XrayConfig) -> Tuple[np.ndarray, str]:
    ds = pydicom.dcmread(str(path))
    arr = ds.pixel_array.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    arr = arr * slope + intercept

    photo = str(getattr(ds, "PhotometricInterpretation", "")).upper()
    if photo == "MONOCHROME1":
        arr = arr.max() - arr

    arr = _normalize_intensity(arr, cfg.p_low, cfg.p_high)
    arr = _resize_2d(arr, cfg.output_resolution_hw)

    view = str(getattr(ds, "ViewPosition", "")).upper().strip()
    return arr, view


def _classify_view(view_text: str) -> Optional[str]:
    text = (view_text or "").upper()
    if "LAT" in text or "LATERAL" in text:
        return "lat"
    if "PA" in text or "AP" in text:
        return "pa"
    return None


def _extract_pa_lat(series_dir: Path, cfg: XrayConfig) -> Tuple[np.ndarray, np.ndarray, str, str]:
    dicoms = sorted(series_dir.glob("*.dcm"))
    if not dicoms:
        raise FileNotFoundError(f"No DICOM files in series dir: {series_dir}")

    pa_img = None
    lat_img = None
    pa_src = ""
    lat_src = ""
    fallback: List[Tuple[np.ndarray, str]] = []

    for path in dicoms:
        image, view = _load_dicom_image(path, cfg)
        fallback.append((image, path.name))
        key = _classify_view(view)
        if key == "pa" and pa_img is None:
            pa_img = image
            pa_src = path.name
        elif key == "lat" and lat_img is None:
            lat_img = image
            lat_src = path.name

    if pa_img is None and fallback:
        pa_img = fallback[0][0]
        pa_src = fallback[0][1]
    if lat_img is None and len(fallback) > 1:
        lat_img = fallback[1][0]
        lat_src = fallback[1][1]
    if lat_img is None and pa_img is not None:
        lat_img = pa_img.copy()
        lat_src = pa_src or "copied_from_pa"
    if pa_img is None and lat_img is not None:
        pa_img = lat_img.copy()
        pa_src = lat_src or "copied_from_lat"

    if pa_img is None or lat_img is None:
        raise RuntimeError(f"Failed to derive PA/LAT from series dir: {series_dir}")

    return pa_img, lat_img, pa_src, lat_src


def _build_geometry(case_id: str, split: str, cfg: XrayConfig, pa_src: str, lat_src: str) -> Dict[str, object]:
    return {
        "case_id": case_id,
        "split": split,
        "views": ["PA", "LAT"],
        "angles_rad": [0.0, 1.57079632679],
        "detector_resolution_hw": [int(cfg.output_resolution_hw[0]), int(cfg.output_resolution_hw[1])],
        "source": "real_dxcr",
        "pa_source_file": pa_src,
        "lat_source_file": lat_src,
    }


def process_xray_jobs(
    paired_manifest_csv: Path,
    raw_dicom_root: Path,
    output_xray_root: Path,
    config: XrayConfig,
    skip_existing: bool = True,
    limit: Optional[int] = None,
    progress_every: int = 25,
) -> List[XrayResult]:
    rows = _read_rows(paired_manifest_csv)
    rows = [r for r in rows if (r.get("ready_for_pairing") or "").strip() == "True"]
    if limit is not None and limit >= 0:
        rows = rows[:limit]

    total = len(rows)
    started = time.time()
    results: List[XrayResult] = []
    processed = 0
    skipped = 0
    failed = 0

    for idx, row in enumerate(rows, start=1):
        case_id = (row.get("patient_id") or "").strip()
        split = (row.get("split") or "train").strip()
        rel_series_dir = _normalize_rel_path((row.get("selected_xray_file_location") or "").strip())
        series_dir = raw_dicom_root / rel_series_dir

        case_dir = output_xray_root / case_id
        out_pa = case_dir / "xray_pa.npy"
        out_lat = case_dir / "xray_lat.npy"
        out_geom = case_dir / "geometry.json"

        if not case_id:
            results.append(
                XrayResult(
                    case_id="",
                    split=split,
                    series_dir=series_dir,
                    output_pa_path=out_pa,
                    output_lat_path=out_lat,
                    output_geometry_path=out_geom,
                    success=False,
                    message="Missing patient_id",
                )
            )
            failed += 1
            continue

        if skip_existing and out_pa.exists() and out_lat.exists() and out_geom.exists():
            results.append(
                XrayResult(
                    case_id=case_id,
                    split=split,
                    series_dir=series_dir,
                    output_pa_path=out_pa,
                    output_lat_path=out_lat,
                    output_geometry_path=out_geom,
                    success=True,
                    message="Skipped existing output",
                )
            )
            skipped += 1
        else:
            try:
                pa, lat, pa_src, lat_src = _extract_pa_lat(series_dir, config)
                case_dir.mkdir(parents=True, exist_ok=True)
                np.save(out_pa, pa)
                np.save(out_lat, lat)
                out_geom.write_text(
                    json.dumps(_build_geometry(case_id, split, config, pa_src, lat_src), indent=2),
                    encoding="utf-8",
                )
                results.append(
                    XrayResult(
                        case_id=case_id,
                        split=split,
                        series_dir=series_dir,
                        output_pa_path=out_pa,
                        output_lat_path=out_lat,
                        output_geometry_path=out_geom,
                        success=True,
                        message="Processed",
                        pa_source=pa_src,
                        lat_source=lat_src,
                    )
                )
                processed += 1
            except Exception as exc:
                results.append(
                    XrayResult(
                        case_id=case_id,
                        split=split,
                        series_dir=series_dir,
                        output_pa_path=out_pa,
                        output_lat_path=out_lat,
                        output_geometry_path=out_geom,
                        success=False,
                        message=str(exc),
                    )
                )
                failed += 1

        should_log = progress_every > 0 and (idx % progress_every == 0 or idx == total)
        if should_log:
            elapsed = time.time() - started
            print(
                f"Xray Progress {idx}/{total} | processed={processed} skipped={skipped} failed={failed} elapsed_s={elapsed:.1f}",
                flush=True,
            )

    return results


def write_xray_report(results: List[XrayResult], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case_id",
                "split",
                "success",
                "message",
                "series_dir",
                "output_pa_path",
                "output_lat_path",
                "output_geometry_path",
                "pa_source",
                "lat_source",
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
                    "series_dir": str(item.series_dir),
                    "output_pa_path": str(item.output_pa_path),
                    "output_lat_path": str(item.output_lat_path),
                    "output_geometry_path": str(item.output_geometry_path),
                    "pa_source": item.pa_source,
                    "lat_source": item.lat_source,
                }
            )
