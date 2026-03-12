import unittest
import numpy as np

from src.preprocess.ct_preprocess import clip_and_normalize_hu, resample_volume_zyx


class TestCTPreprocessUtils(unittest.TestCase):
    def test_clip_and_normalize(self) -> None:
        arr = np.array([[-1200.0, -1000.0, 0.0, 400.0, 600.0]], dtype=np.float32)
        out = clip_and_normalize_hu(arr, (-1000.0, 400.0), normalize=True)
        self.assertAlmostEqual(float(out.min()), 0.0, places=6)
        self.assertAlmostEqual(float(out.max()), 1.0, places=6)
        self.assertAlmostEqual(float(out[0, 2]), (0.0 + 1000.0) / 1400.0, places=6)

    def test_resample_changes_shape(self) -> None:
        vol = np.zeros((10, 20, 30), dtype=np.float32)
        src = (2.0, 1.0, 1.0)
        tgt = (1.0, 1.0, 1.0)
        out = resample_volume_zyx(vol, src, tgt)
        self.assertEqual(out.shape[0], 20)
        self.assertEqual(out.shape[1], 20)
        self.assertEqual(out.shape[2], 30)


if __name__ == "__main__":
    unittest.main()
