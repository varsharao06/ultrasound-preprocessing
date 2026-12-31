"""Verify the saved totals and every integer threshold using aggregate constraints."""

import json
import unittest

from edge_changes import SOURCE, analyze, audit, bounds


class EdgeTests(unittest.TestCase):
    def setUp(self):
        self.record = json.loads(SOURCE.read_text(encoding="utf-8"))

    def test_border_shares(self):
        shares = audit()["border_percent"]
        self.assertEqual(round(shares["pixels"], 2), 12.11)
        self.assertEqual(round(shares["changed"], 2), 98.25)
        self.assertEqual(round(shares["absolute_sum"], 2), 99.87)

    def test_interior_changes_are_one_level(self):
        row = audit()["regions"]["interior"]
        self.assertEqual(row["mean_when_changed"], 1)
        self.assertEqual(row["bounds"][1], (220, 220))
        self.assertTrue(all(row["bounds"][t] == (0, 0) for t in range(2, 256)))

    def test_border_examples(self):
        limits = audit()["regions"]["border"]["bounds"]
        self.assertEqual(limits[1], (12362, 12362))
        self.assertEqual(limits[2], (604, 12362))
        self.assertEqual(limits[14], (21, 11795))
        self.assertEqual(limits[15], (0, 10952))
        self.assertEqual(limits[255], (0, 603))

    def test_endpoints_and_neighbors(self):
        for row in audit()["regions"].values():
            c, s = row["changed"], row["absolute_sum"]
            for t, (lo, hi) in row["bounds"].items():

                def possible(k, c=c, s=s, t=t):
                    return (
                        0 <= k <= c
                        and (t > 1 or k == c)
                        and k * t + (c - k) <= s <= k * 255 + (c - k) * (t - 1)
                    )

                self.assertLessEqual(lo, hi)
                self.assertTrue(possible(lo) and possible(hi))
                self.assertFalse(possible(lo - 1) or possible(hi + 1))

    def test_no_changes(self):
        self.assertEqual(bounds(0, 0, 14), (0, 0))

    def test_bad_thresholds(self):
        for t in (0, 256, True, 2.5):
            with self.subTest(t=t), self.assertRaises(ValueError):
                bounds(220, 220, t)

    def test_bad_totals(self):
        for args in ((220, 219), (1, 256), (-1, 0), (False, 0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                bounds(*args, 2)

    def test_wrong_geometry(self):
        self.record["border_width"] += 1
        with self.assertRaises(ValueError):
            analyze(self.record)

    def test_too_many_changes(self):
        self.record["border"]["changed"] = self.record["border"]["pixels"] + 1
        with self.assertRaises(ValueError):
            analyze(self.record)


if __name__ == "__main__":
    unittest.main()
