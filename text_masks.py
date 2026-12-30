"""Measure how two ultrasound text masking rules affect grayscale pixels."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from preprocess import inputs, validate

RECORDED = Path(__file__).with_name("mask_counts.json")
RULES = ("fixed", "otsu_before_dilation", "otsu_dilated")


def candidate_mask(image, *, adaptive):
    """Fill accepted external contours from the original top-hat filters."""
    validate(image)
    size = 5 if adaptive else 4
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    bright = cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel)
    mode = cv2.THRESH_BINARY | (cv2.THRESH_OTSU if adaptive else 0)
    _, binary = cv2.threshold(bright, 0 if adaptive else 40, 255, mode)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(image)
    for contour in contours:
        if 5 < cv2.contourArea(contour) < (200 if adaptive else 180):
            cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
    return mask


def masks(image):
    fixed = candidate_mask(image, adaptive=False)
    adaptive = candidate_mask(image, adaptive=True)
    expanded = cv2.dilate(
        adaptive, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1
    )
    return fixed, adaptive, expanded


def restore(image, mask):
    return cv2.inpaint(image, mask, 2, cv2.INPAINT_TELEA)


def summarize(images):
    totals = {"panels": 0, "pixels": 0, "both": 0}
    for key in RULES:
        totals[key] = {"selected": 0, "changed": 0, "absolute_change": 0}
    for image in images:
        variants = masks(image)
        totals["panels"] += 1
        totals["pixels"] += image.size
        totals["both"] += cv2.countNonZero(cv2.bitwise_and(variants[0], variants[2]))
        for key, mask in zip(RULES, variants, strict=True):
            delta = cv2.absdiff(image, restore(image, mask))
            if np.any(delta[mask == 0]):
                raise ValueError("Unmasked pixels changed")
            totals[key]["selected"] += cv2.countNonZero(mask)
            totals[key]["changed"] += cv2.countNonZero(delta)
            totals[key]["absolute_change"] += int(delta.sum())
    return totals


def analyze(report):
    n = report["pixels"]
    if (
        type(n) is not int
        or type(report["panels"]) is not int
        or not 0 < report["panels"] <= n
    ):
        raise ValueError("Invalid panel totals")
    for key in RULES:
        row = report[key]
        selected, changed, delta = (
            row[k] for k in ("selected", "changed", "absolute_change")
        )
        if any(type(v) is not int for v in (selected, changed, delta)) or not (
            0 <= changed <= selected <= n and changed <= delta <= 255 * changed
        ):
            raise ValueError("Invalid pixel counts")
    a, b, c = (report[k]["selected"] for k in RULES)
    both = report["both"]
    if type(both) is not int or not max(0, a + c - n) <= both <= min(a, c) or b > c:
        raise ValueError("Inconsistent mask overlap or dilation")
    union = a + c - both
    return {
        "fixed_only": a - both,
        "dilated_only": c - both,
        "union": union,
        "overlap_fraction": both / union if union else None,
        "added_by_dilation": c - b,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, nargs="?", help="Optional private folder of local images"
    )
    args = parser.parse_args()
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    try:
        report = (
            summarize(inputs(args.folder))
            if args.folder
            else json.loads(RECORDED.read_text())
        )
        print(json.dumps({"counts": report, "comparison": analyze(report)}, indent=2))
    except (OSError, ValueError, KeyError, TypeError, cv2.error):
        parser.exit(1, "Check input formats and counts. No report generated.\n")
