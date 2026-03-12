from pathlib import Path
import tempfile
import csv
import unittest

from src.preprocess.planning import build_ct_jobs


class TestCTJobPlanning(unittest.TestCase):
    def test_build_jobs_uses_metadata_locations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_series = root / "raw_series.csv"
            metadata = root / "metadata.csv"
            split_dir = root / "splits"
            raw_root = root / "raw"
            output_root = root / "processed"

            split_dir.mkdir(parents=True)
            raw_root.mkdir(parents=True)
            (output_root / "P1").mkdir(parents=True)

            (split_dir / "train_ids.txt").write_text("P1\n", encoding="utf-8")
            (split_dir / "val_ids.txt").write_text("", encoding="utf-8")
            (split_dir / "test_ids.txt").write_text("", encoding="utf-8")
            (split_dir / "ext_ids.txt").write_text("", encoding="utf-8")

            with raw_series.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["patient_id", "study_uid", "series_uid", "modality", "n_slices", "slice_thickness", "pixel_spacing", "kernel", "kvp", "source_dataset"])
                writer.writeheader()
                writer.writerow({"patient_id": "P1", "study_uid": "S1", "series_uid": "X1", "modality": "CT", "n_slices": "10", "slice_thickness": "", "pixel_spacing": "", "kernel": "", "kvp": "", "source_dataset": "lidc"})

            with metadata.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["Series UID", "Subject ID", "Study UID", "Modality", "Number of Images", "File Location"])
                writer.writeheader()
                writer.writerow({"Series UID": "X1", "Subject ID": "P1", "Study UID": "S1", "Modality": "CT", "Number of Images": "10", "File Location": ".\\LIDC-IDRI\\P1\\STUDY\\SERIES"})

            expected_source = raw_root / "LIDC-IDRI" / "P1" / "STUDY" / "SERIES"
            expected_source.mkdir(parents=True)

            jobs = build_ct_jobs(
                raw_series_csv=raw_series,
                metadata_csv=metadata,
                split_dir=split_dir,
                output_ct_root=output_root,
                raw_root=raw_root,
            )

            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0].case_id, "P1")
            self.assertTrue(jobs[0].source_exists)
            self.assertEqual(jobs[0].split, "train")
            self.assertEqual(jobs[0].series_path, expected_source)


if __name__ == "__main__":
    unittest.main()
