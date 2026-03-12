import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.dataio.dataset import XRayCTDataset, create_batch


class TestDataLoader(unittest.TestCase):
    def test_dataset_and_batch_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            case = "CASE_A"
            (root / "data/processed/ct_1p5mm" / case).mkdir(parents=True, exist_ok=True)
            (root / "data/processed/drr_pa_lat_256" / case).mkdir(parents=True, exist_ok=True)
            (root / "data/index").mkdir(parents=True, exist_ok=True)

            np.save(root / f"data/processed/ct_1p5mm/{case}/ct.npy", np.zeros((10, 12, 14), dtype=np.float32))
            np.save(root / f"data/processed/drr_pa_lat_256/{case}/drr_pa.npy", np.ones((16, 16), dtype=np.float32))
            np.save(root / f"data/processed/drr_pa_lat_256/{case}/drr_lat.npy", np.ones((16, 16), dtype=np.float32) * 0.5)
            (root / f"data/processed/drr_pa_lat_256/{case}/geometry.json").write_text(
                json.dumps({"angles_rad": [0.0, 1.57079632679]}), encoding="utf-8"
            )

            manifest = root / "data/index/manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["case_id", "ct_path", "drr_pa_path", "drr_lat_path", "geometry_path", "dataset", "split", "qc_pass"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "case_id": case,
                        "ct_path": f"data/processed/ct_1p5mm/{case}/ct.npy",
                        "drr_pa_path": f"data/processed/drr_pa_lat_256/{case}/drr_pa.npy",
                        "drr_lat_path": f"data/processed/drr_pa_lat_256/{case}/drr_lat.npy",
                        "geometry_path": f"data/processed/drr_pa_lat_256/{case}/geometry.json",
                        "dataset": "lidc",
                        "split": "train",
                        "qc_pass": "0",
                    }
                )

            ds = XRayCTDataset(root=root, manifest_csv=manifest, split="train")
            self.assertEqual(len(ds), 1)
            item = ds[0]
            self.assertEqual(item.ct.shape, (10, 12, 14))

            batch = create_batch([item], as_torch=False)
            self.assertEqual(batch["ct"].shape, (1, 1, 10, 12, 14))
            self.assertEqual(batch["drr"].shape, (1, 2, 16, 16))
            self.assertEqual(batch["geometry"].shape, (1, 2))

    def test_batch_padding_for_variable_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data/processed/ct_1p5mm").mkdir(parents=True, exist_ok=True)
            (root / "data/processed/drr_pa_lat_256").mkdir(parents=True, exist_ok=True)
            (root / "data/index").mkdir(parents=True, exist_ok=True)

            rows = []
            for case, ct_shape in (("CASE_A", (10, 12, 14)), ("CASE_B", (8, 10, 16))):
                (root / f"data/processed/ct_1p5mm/{case}").mkdir(parents=True, exist_ok=True)
                (root / f"data/processed/drr_pa_lat_256/{case}").mkdir(parents=True, exist_ok=True)
                np.save(root / f"data/processed/ct_1p5mm/{case}/ct.npy", np.zeros(ct_shape, dtype=np.float32))
                np.save(root / f"data/processed/drr_pa_lat_256/{case}/drr_pa.npy", np.ones((16, 16), dtype=np.float32))
                np.save(root / f"data/processed/drr_pa_lat_256/{case}/drr_lat.npy", np.ones((16, 16), dtype=np.float32))
                (root / f"data/processed/drr_pa_lat_256/{case}/geometry.json").write_text(
                    json.dumps({"angles_rad": [0.0, 1.57079632679]}), encoding="utf-8"
                )
                rows.append(
                    {
                        "case_id": case,
                        "ct_path": f"data/processed/ct_1p5mm/{case}/ct.npy",
                        "drr_pa_path": f"data/processed/drr_pa_lat_256/{case}/drr_pa.npy",
                        "drr_lat_path": f"data/processed/drr_pa_lat_256/{case}/drr_lat.npy",
                        "geometry_path": f"data/processed/drr_pa_lat_256/{case}/geometry.json",
                        "dataset": "lidc",
                        "split": "train",
                        "qc_pass": "0",
                    }
                )

            manifest = root / "data/index/manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["case_id", "ct_path", "drr_pa_path", "drr_lat_path", "geometry_path", "dataset", "split", "qc_pass"],
                )
                writer.writeheader()
                writer.writerows(rows)

            ds = XRayCTDataset(root=root, manifest_csv=manifest, split="train")
            batch = create_batch([ds[0], ds[1]], as_torch=False)
            self.assertEqual(batch["ct"].shape, (2, 1, 10, 12, 16))


if __name__ == "__main__":
    unittest.main()
