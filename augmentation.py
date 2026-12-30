"""Compare ultrasound augmentation effects in memory and print pooled counts."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from preprocess import inputs, validate


def rotation(shape):
    height, width = shape
    return cv2.getRotationMatrix2D((width // 2, height // 2), 10, 1.0)


def warp(image, border):
    height, width = image.shape
    return cv2.warpAffine(
        image,
        rotation(image.shape),
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=border,
        borderValue=0,
    )


def variants(image):
    """Apply each notebook operation independently to a grayscale uint8 image."""
    validate(image)
    return (
        cv2.flip(image, 1),
        warp(image, cv2.BORDER_REFLECT),
        cv2.convertScaleAbs(image, alpha=1.1, beta=10),
    )


def outside_support(shape):
    """Estimate which output pixels are sampled at least partly outside the input."""
    coverage = warp(np.ones(shape, dtype=np.float32), cv2.BORDER_CONSTANT)
    return coverage < 1.0


def summarize(images):
    totals = {
        "panels": 0,
        "pixels": 0,
        "flip_twice_exact": 0,
        "rotation_outside": 0,
        "outside_changed": 0,
        "interior_changed": 0,
        "interior_max_delta": 0,
        "black_before": 0,
        "white_before": 0,
        "newly_white": 0,
        "white_after": 0,
    }
    for image in images:
        flipped, rotated, bright = variants(image)
        outside = outside_support(image.shape)
        delta = cv2.absdiff(rotated, warp(image, cv2.BORDER_CONSTANT))
        changed = delta != 0

        totals["panels"] += 1
        totals["pixels"] += image.size
        totals["flip_twice_exact"] += int(np.array_equal(cv2.flip(flipped, 1), image))
        totals["rotation_outside"] += int(np.count_nonzero(outside))
        totals["outside_changed"] += int(np.count_nonzero(changed & outside))
        totals["interior_changed"] += int(np.count_nonzero(changed & ~outside))
        totals["interior_max_delta"] = max(
            totals["interior_max_delta"], int(delta[~outside].max(initial=0))
        )
        totals["black_before"] += int(np.count_nonzero(image == 0))
        totals["white_before"] += int(np.count_nonzero(image == 255))
        totals["newly_white"] += int(np.count_nonzero((bright == 255) & (image < 255)))
        totals["white_after"] += int(np.count_nonzero(bright == 255))
    if not totals["panels"]:
        raise ValueError("No input images")
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--no-ipp", action="store_true", help="Disable OpenCV IPP for this process"
    )
    args = parser.parse_args()
    if args.no_ipp and hasattr(cv2, "ipp"):
        cv2.ipp.setUseIPP(False)
    cv2.setLogLevel(0)
    try:
        report = summarize(inputs(args.folder))
        report["ipp_enabled"] = cv2.ipp.useIPP() if hasattr(cv2, "ipp") else None
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, cv2.error):
        parser.exit(1, "Check folder and image formats. No report generated.\n")
