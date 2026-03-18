from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


@dataclass
class DatasetItem:
    case_id: str
    split: str
    ct: np.ndarray
    drr_pa: np.ndarray
    drr_lat: np.ndarray
    geometry: Dict[str, object]


class XRayCTDataset:
    def __init__(
        self,
        root: Path,
        manifest_csv: Path,
        split: Optional[str] = None,
        limit: Optional[int] = None,
        shuffle: bool = False,
        seed: int = 42,
    ) -> None:
        self.root = Path(root)
        self.manifest_csv = Path(manifest_csv)
        self.split = split
        self.records = self._load_records()
        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(self.records)
        if limit is not None and limit >= 0:
            self.records = self.records[:limit]

    def _load_records(self) -> List[Dict[str, str]]:
        with self.manifest_csv.open("r", newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        if self.split:
            rows = [r for r in rows if (r.get("split") or "").strip() == self.split]
        return rows

    def __len__(self) -> int:
        return len(self.records)

    def _resolve(self, rel_path: str) -> Path:
        return self.root / rel_path.replace("\\", "/")

    def __getitem__(self, index: int) -> DatasetItem:
        row = self.records[index]
        case_id = (row.get("case_id") or "").strip()
        split = (row.get("split") or "train").strip()

        ct_path = self._resolve((row.get("ct_path") or "").strip())
        xray_pa_rel = (row.get("xray_pa_path") or "").strip()
        xray_lat_rel = (row.get("xray_lat_path") or "").strip()
        drr_pa_rel = (row.get("drr_pa_path") or "").strip()
        drr_lat_rel = (row.get("drr_lat_path") or "").strip()

        if xray_pa_rel and xray_lat_rel:
            xray_pa_path = self._resolve(xray_pa_rel)
            xray_lat_path = self._resolve(xray_lat_rel)
            use_xray = xray_pa_path.exists() and xray_lat_path.exists()
        else:
            use_xray = False

        pa_rel = xray_pa_rel if use_xray else drr_pa_rel
        lat_rel = xray_lat_rel if use_xray else drr_lat_rel

        pa_path = self._resolve(pa_rel)
        lat_path = self._resolve(lat_rel)
        geom_path = self._resolve((row.get("geometry_path") or "").strip())

        ct = np.load(ct_path).astype(np.float32)
        drr_pa = np.load(pa_path).astype(np.float32)
        drr_lat = np.load(lat_path).astype(np.float32)
        geometry = json.loads(geom_path.read_text(encoding="utf-8"))

        return DatasetItem(
            case_id=case_id,
            split=split,
            ct=ct,
            drr_pa=drr_pa,
            drr_lat=drr_lat,
            geometry=geometry,
        )


def _pad_to_shape(array: np.ndarray, target_shape: Sequence[int]) -> np.ndarray:
    if array.ndim != len(target_shape):
        raise ValueError(f"Cannot pad array with ndim={array.ndim} to target dims={len(target_shape)}")
    pad_width = []
    for src, tgt in zip(array.shape, target_shape):
        if src > tgt:
            raise ValueError(f"Source dimension {src} exceeds target {tgt}")
        pad_width.append((0, int(tgt - src)))
    return np.pad(array, pad_width=pad_width, mode="constant", constant_values=0).astype(np.float32)


def create_batch(items: Sequence[DatasetItem], as_torch: bool = True) -> Dict[str, object]:
    if not items:
        raise ValueError("Empty item sequence")

    max_ct_shape = tuple(max(x.ct.shape[i] for x in items) for i in range(3))
    max_pa_shape = tuple(max(x.drr_pa.shape[i] for x in items) for i in range(2))
    max_lat_shape = tuple(max(x.drr_lat.shape[i] for x in items) for i in range(2))

    ct_padded = [_pad_to_shape(x.ct, max_ct_shape) for x in items]
    pa_padded = [_pad_to_shape(x.drr_pa, max_pa_shape) for x in items]
    lat_padded = [_pad_to_shape(x.drr_lat, max_lat_shape) for x in items]

    ct = np.stack(ct_padded, axis=0)[:, None, ...]                       # [B,1,D,H,W]
    drr_pa = np.stack(pa_padded, axis=0)[:, None, ...]                   # [B,1,H,W]
    drr_lat = np.stack(lat_padded, axis=0)[:, None, ...]                 # [B,1,H,W]
    drr = np.concatenate([drr_pa, drr_lat], axis=1)                     # [B,2,H,W]

    angle_map = []
    for x in items:
        angles = x.geometry.get("angles_rad", [0.0, 1.57079632679])
        pa_angle = float(angles[0]) if len(angles) > 0 else 0.0
        lat_angle = float(angles[1]) if len(angles) > 1 else 1.57079632679
        angle_map.append([pa_angle, lat_angle])
    geometry = np.asarray(angle_map, dtype=np.float32)                  # [B,2]

    batch = {
        "case_id": [x.case_id for x in items],
        "split": [x.split for x in items],
        "ct": ct,
        "drr": drr,
        "geometry": geometry,
    }

    if as_torch and torch is not None:
        batch["ct"] = torch.from_numpy(batch["ct"])
        batch["drr"] = torch.from_numpy(batch["drr"])
        batch["geometry"] = torch.from_numpy(batch["geometry"])

    return batch
