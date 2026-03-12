from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/index/manifest.csv"


FIELDNAMES = [
    "case_id",
    "ct_path",
    "drr_pa_path",
    "drr_lat_path",
    "geometry_path",
    "dataset",
    "split",
    "qc_pass",
]

ROWS = [
    {
        "case_id": "CASE_0001",
        "ct_path": "data/processed/ct_1p5mm/CASE_0001/ct.npy",
        "drr_pa_path": "data/processed/drr_pa_lat_256/CASE_0001/drr_pa.npy",
        "drr_lat_path": "data/processed/drr_pa_lat_256/CASE_0001/drr_lat.npy",
        "geometry_path": "data/processed/drr_pa_lat_256/CASE_0001/geometry.json",
        "dataset": "lidc",
        "split": "train",
        "qc_pass": "1",
    },
    {
        "case_id": "CASE_0002",
        "ct_path": "data/processed/ct_1p5mm/CASE_0002/ct.npy",
        "drr_pa_path": "data/processed/drr_pa_lat_256/CASE_0002/drr_pa.npy",
        "drr_lat_path": "data/processed/drr_pa_lat_256/CASE_0002/drr_lat.npy",
        "geometry_path": "data/processed/drr_pa_lat_256/CASE_0002/geometry.json",
        "dataset": "lidc",
        "split": "val",
        "qc_pass": "1",
    },
    {
        "case_id": "CASE_0003",
        "ct_path": "data/processed/ct_1p5mm/CASE_0003/ct.npy",
        "drr_pa_path": "data/processed/drr_pa_lat_256/CASE_0003/drr_pa.npy",
        "drr_lat_path": "data/processed/drr_pa_lat_256/CASE_0003/drr_lat.npy",
        "geometry_path": "data/processed/drr_pa_lat_256/CASE_0003/geometry.json",
        "dataset": "lidc",
        "split": "test",
        "qc_pass": "1",
    },
]


def main() -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(ROWS)
    print(f"Sample manifest written: {MANIFEST}")


if __name__ == "__main__":
    main()
