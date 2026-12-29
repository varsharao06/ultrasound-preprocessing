import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from preprocess import compare, inputs, neighbor, validate


class Record(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(Path(__file__).with_name("recorded.json").read_text())

    def test_pixels(self):
        n, w = self.data["images"], self.data["border_width"]
        self.assertEqual((n, w), (6, 8))
        self.assertEqual(self.data["interior"]["pixels"], n * (256 - 2 * w) ** 2)
        self.assertEqual(
            self.data["border"]["pixels"], n * (256**2 - (256 - 2 * w) ** 2)
        )

    def test_rates(self):
        for key in ("border", "interior"):
            row = self.data[key]
            self.assertEqual(
                row["changed_percent"], round(row["changed"] * 100 / row["pixels"], 4)
            )
            self.assertEqual(
                row["mean_absolute_difference"],
                round(row["absolute_sum"] / row["pixels"], 4),
            )

    def test_bounds(self):
        for key in ("border", "interior"):
            row = self.data[key]
            self.assertTrue(0 <= row["changed"] <= row["pixels"])
            self.assertTrue(
                row["changed"] <= row["absolute_sum"] <= 255 * row["changed"]
            )


class Operations(unittest.TestCase):
    def test_wrap(self):
        grid = np.arange(12).reshape(3, 4)
        for shift in (-1, 1):
            for axis in (0, 1):
                np.testing.assert_array_equal(
                    neighbor(grid, shift, axis, "wrap"), np.roll(grid, shift, axis=axis)
                )

    def test_replicate(self):
        grid = np.arange(12).reshape(3, 4)
        for shift in (-1, 1):
            for axis in (0, 1):
                size = grid.shape[axis]
                indices = np.clip(np.arange(size) - shift, 0, size - 1)
                np.testing.assert_array_equal(
                    neighbor(grid, shift, axis, "replicate"),
                    np.take(grid, indices, axis=axis),
                )

    def test_invalid_setting(self):
        with self.assertRaises(ValueError):
            neighbor(None, 1, 0, "unknown")

    def test_bad_image(self):
        for item in (
            None,
            np.empty((0, 2), dtype=np.uint8),
            np.empty((3, 4, 3), dtype=np.uint8),
            np.empty((3, 4), dtype=float),
        ):
            with self.assertRaises(ValueError):
                validate(item)

    def test_empty_directory(self):
        with TemporaryDirectory() as folder, self.assertRaises(ValueError):
            compare(inputs(Path(folder)))
