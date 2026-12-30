import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from augmentation import outside_support, summarize, variants

ROOT = Path(__file__).resolve().parent


class AugmentationChecks(unittest.TestCase):
    def test_transfer_function(self):
        # Complete 8-bit numerical domain. This is not a scan or evaluation data.
        levels = np.arange(256, dtype=np.uint8).reshape(16, 16)
        bright = variants(levels)[2]
        self.assertEqual(bright.flat[0], 10)
        self.assertEqual(bright.flat[222], 254)
        self.assertEqual(np.flatnonzero(bright == 255).tolist(), list(range(223, 256)))

    def test_horizontal_flip_and_input_preservation(self):
        levels = np.arange(256, dtype=np.uint8).reshape(16, 16)
        before = levels.copy()
        flip, rotation, adjusted = variants(levels)
        for output in (flip, rotation, adjusted):
            self.assertEqual(output.shape, before.shape)
            self.assertEqual(output.dtype, before.dtype)
        np.testing.assert_array_equal(levels, before)
        np.testing.assert_array_equal(flip[:, ::-1], before)

    def test_rotation_support(self):
        mask = outside_support((100, 120))
        self.assertTrue(mask[0, 0])
        self.assertFalse(mask[50, 60])
        self.assertEqual(mask.shape, (100, 120))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            summarize([])
        for bad in [None, np.empty((3, 3, 3), dtype=np.uint8), np.empty((3, 3))]:
            with self.assertRaises(ValueError):
                variants(bad)

    def test_recorded_counts(self):
        pair = json.loads((ROOT / "augmentation_counts.json").read_text())
        for data in pair.values():
            self.assertEqual(data["panels"], 6)
            self.assertEqual(data["flip_twice_exact"], data["panels"])
            self.assertEqual(data["pixels"], 867933)
            self.assertEqual(
                data["newly_white"], data["white_after"] - data["white_before"]
            )
            self.assertEqual(
                round(100 * data["newly_white"] / data["pixels"], 4), 13.2973
            )
            self.assertLessEqual(data["outside_changed"], data["rotation_outside"])
            self.assertLessEqual(
                data["interior_changed"], data["pixels"] - data["rotation_outside"]
            )

    def test_recorded_control(self):
        pair = json.loads((ROOT / "augmentation_counts.json").read_text())
        a, b = pair["default"], pair["without_ipp"]
        self.assertTrue(a["ipp_enabled"])
        self.assertFalse(b["ipp_enabled"])
        self.assertEqual((a["interior_changed"], b["interior_changed"]), (43, 0))
        self.assertEqual((a["interior_max_delta"], b["interior_max_delta"]), (1, 0))
        self.assertEqual(a["outside_changed"], b["outside_changed"])

    def test_pooled_counts_on_value_range(self):
        levels = np.arange(256, dtype=np.uint8).reshape(16, 16)
        data = summarize(iter([levels, levels]))
        self.assertEqual(data["pixels"], 512)
        self.assertEqual(data["newly_white"], 64)
        self.assertEqual(data["white_after"], 66)
        self.assertEqual(data["flip_twice_exact"], 2)

    def test_empty_folder_hides_path(self):
        with TemporaryDirectory() as folder:
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "augmentation.py"),
                    folder,
                    "--no-ipp",
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, "")
            self.assertNotIn(folder, result.stderr)


if __name__ == "__main__":
    unittest.main()
