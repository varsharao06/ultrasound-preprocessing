"""Check the saved counts and fail closed on inconsistent measurements."""

import json
import subprocess
import sys
import unittest

from text_masks import RECORDED, analyze, summarize


class MaskTests(unittest.TestCase):
    def setUp(self):
        self.counts = json.loads(RECORDED.read_text())

    def test_command_line_summary(self):
        result = subprocess.run(
            [sys.executable, str(RECORDED.with_name("text_masks.py"))],
            check=True,
            capture_output=True,
            text=True,
        )
        report = json.loads(result.stdout)
        self.assertEqual(report["counts"], self.counts)
        self.assertEqual(report["comparison"], analyze(self.counts))

    def test_same_panel_totals_as_augmentation(self):
        prior = json.loads(RECORDED.with_name("augmentation_counts.json").read_text())[
            "default"
        ]
        for key in ("panels", "pixels"):
            self.assertEqual(self.counts[key], prior[key])

    def test_intersection_and_union(self):
        result = analyze(self.counts)
        self.assertEqual(result["union"], 78932)
        self.assertAlmostEqual(result["overlap_fraction"], 4641 / 78932)
        self.assertEqual(result["fixed_only"], 4439)
        self.assertEqual(result["dilated_only"], 69852)

    def test_expansion(self):
        self.assertEqual(analyze(self.counts)["added_by_dilation"], 38008)

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            analyze(summarize([]))

    def test_impossible_intersection(self):
        self.counts["both"] = self.counts["fixed"]["selected"] + 1
        with self.assertRaises(ValueError):
            analyze(self.counts)

    def test_impossible_change(self):
        self.counts["fixed"]["changed"] = self.counts["fixed"]["selected"] + 1
        with self.assertRaises(ValueError):
            analyze(self.counts)

    def test_out_of_range_intensity(self):
        self.counts["otsu_dilated"]["absolute_change"] = (
            256 * self.counts["otsu_dilated"]["changed"]
        )
        with self.assertRaises(ValueError):
            analyze(self.counts)

    def test_shrinking_dilation(self):
        self.counts["otsu_dilated"], self.counts["otsu_before_dilation"] = (
            self.counts["otsu_before_dilation"],
            self.counts["otsu_dilated"],
        )
        with self.assertRaises(ValueError):
            analyze(self.counts)
