from pathlib import Path
import csv
import unittest

from src.dataset_tools.validate import validate_manifest


class TestManifestValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path("tests/tmp_manifest.csv")

    def tearDown(self) -> None:
        if self.tmp.exists():
            self.tmp.unlink()

    def test_valid_manifest(self):
        fieldnames = [
            "case_id", "ct_path", "drr_pa_path", "drr_lat_path", "geometry_path", "dataset", "split", "qc_pass"
        ]
        rows = [{
            "case_id": "CASE_A",
            "ct_path": "a",
            "drr_pa_path": "b",
            "drr_lat_path": "c",
            "geometry_path": "d",
            "dataset": "lidc",
            "split": "train",
            "qc_pass": "1",
        }]
        with self.tmp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        ok, errors = validate_manifest(self.tmp)
        self.assertTrue(ok)
        self.assertEqual(errors, [])

    def test_duplicate_case_id_fails(self):
        fieldnames = [
            "case_id", "ct_path", "drr_pa_path", "drr_lat_path", "geometry_path", "dataset", "split", "qc_pass"
        ]
        rows = [
            {
                "case_id": "CASE_A", "ct_path": "a", "drr_pa_path": "b", "drr_lat_path": "c",
                "geometry_path": "d", "dataset": "lidc", "split": "train", "qc_pass": "1"
            },
            {
                "case_id": "CASE_A", "ct_path": "a", "drr_pa_path": "b", "drr_lat_path": "c",
                "geometry_path": "d", "dataset": "lidc", "split": "val", "qc_pass": "1"
            },
        ]
        with self.tmp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        ok, errors = validate_manifest(self.tmp)
        self.assertFalse(ok)
        self.assertTrue(any("Duplicate" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
