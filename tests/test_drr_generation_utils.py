import unittest
import numpy as np

from src.preprocess.drr_generate import generate_biplanar_drr


class TestDRRGenerationUtils(unittest.TestCase):
    def test_generate_shapes_and_range(self) -> None:
        volume = np.ones((20, 30, 40), dtype=np.float32) * 0.5
        pa, lat = generate_biplanar_drr(volume, output_resolution_hw=(64, 64), attenuation_scale=1.0)

        self.assertEqual(pa.shape, (64, 64))
        self.assertEqual(lat.shape, (64, 64))
        self.assertGreaterEqual(float(pa.min()), 0.0)
        self.assertLessEqual(float(pa.max()), 1.0)
        self.assertGreaterEqual(float(lat.min()), 0.0)
        self.assertLessEqual(float(lat.max()), 1.0)

    def test_nonuniform_volume_changes_projection(self) -> None:
        volume = np.zeros((10, 10, 10), dtype=np.float32)
        volume[:, :, :5] = 1.0
        pa, lat = generate_biplanar_drr(volume, output_resolution_hw=(32, 32), attenuation_scale=0.5)
        self.assertFalse(np.allclose(pa, lat))


if __name__ == "__main__":
    unittest.main()
