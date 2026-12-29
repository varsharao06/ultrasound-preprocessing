"""Ultrasound preprocessing paths adapted from two experimental notebooks."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def validate(image):
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 2
        or image.dtype != np.uint8
        or min(image.shape) < 2
    ):
        raise ValueError(
            "Expected a grayscale uint8 array with both dimensions at least two"
        )


def cnn_input(image):
    """Return repeated grayscale channels in [0,1], as in the 224-pixel notebook."""
    validate(image)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(image)
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)
    scaled = (
        cv2.resize(blurred, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)
        / 255.0
    )
    return np.stack((scaled,) * 3, axis=-1)


def neighbor(x, shift, axis, boundary):
    """Shift by one pixel. Replication makes the outward difference zero."""
    if (
        shift not in (-1, 1)
        or axis not in (0, 1)
        or boundary not in ("wrap", "replicate")
    ):
        raise ValueError("Unexpected neighborhood setting")
    result = np.roll(x, shift, axis=axis)
    if boundary == "replicate":
        edge = 0 if shift == 1 else -1
        if axis == 0:
            result[edge, :] = x[edge, :]
        else:
            result[:, edge] = x[:, edge]
    return result


def diffuse(image, boundary):
    """Preserve the source diffusion formula, 15 iterations and time step 0.15."""
    x = image.astype(np.float64)
    eps = 1e-8
    for _ in range(15):
        down = neighbor(x, -1, 0, boundary) - x
        up = neighbor(x, 1, 0, boundary) - x
        right = neighbor(x, -1, 1, boundary) - x
        left = neighbor(x, 1, 1, boundary) - x
        grad2 = (down**2 + up**2 + right**2 + left**2) / (x**2 + eps)
        lap = (down + up + right + left) / (x + eps)
        q2 = (0.5 * grad2 - 0.0625 * lap**2) / ((1 + 0.25 * lap) ** 2 + eps)
        baseline = np.var(x) / (np.mean(x) ** 2 + eps)
        c = 1 / (1 + np.maximum(0, q2 - baseline) / (baseline * (1 + baseline) + eps))
        divergence = (
            neighbor(c, -1, 0, boundary) * down
            + c * up
            + neighbor(c, -1, 1, boundary) * right
            + c * left
        )
        x += (0.15 / 4) * divergence
    return x


def minmax(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


def diffusion_input(image, *, boundary="wrap"):
    """Return the post-diffusion 8-bit map and the final standardized array."""
    validate(image)
    h, w = image.shape
    cropped = image[int(0.1 * h) : int(0.9 * h), int(0.1 * w) : int(0.9 * w)]
    resized = cv2.resize(cropped, (256, 256), interpolation=cv2.INTER_AREA)
    result = diffuse(minmax(resized), boundary)
    filtered = np.clip(minmax(result) * 255, 0, 255).astype(np.uint8)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(filtered)
    smoothed = cv2.GaussianBlur(enhanced, (5, 5), sigmaX=1.0)
    standardized = (smoothed - np.mean(smoothed)) / (np.std(smoothed) + 1e-8)
    return filtered, standardized


def compare(images):
    """Compare the two diffusion boundary rules, with one vote per pixel."""
    inner = np.zeros((256, 256), dtype=bool)
    inner[8:-8, 8:-8] = True
    totals = {key: [0, 0, 0] for key in ("border", "interior")}
    n = 0
    for image in images:
        cnn = cnn_input(image)
        wrap, a = diffusion_input(image)
        replicate, b = diffusion_input(image, boundary="replicate")
        if cnn.shape != (224, 224, 3) or not all(
            np.isfinite(v).all() for v in (cnn, a, b)
        ):
            raise ValueError("Unexpected output")
        delta = cv2.absdiff(wrap, replicate)
        for key, mask in (("border", ~inner), ("interior", inner)):
            values = delta[mask]
            row = totals[key]
            row[0] += values.size
            row[1] += int(np.count_nonzero(values))
            row[2] += int(values.sum())
        n += 1
    if not n:
        raise ValueError("No images")
    report = {"images": n, "border_width": 8}
    for key, (pixels, changed, absolute) in totals.items():
        report[key] = {
            "pixels": pixels,
            "changed": changed,
            "absolute_sum": absolute,
            "changed_percent": round(100 * changed / pixels, 4),
            "mean_absolute_difference": round(absolute / pixels, 4),
        }
    return report


def inputs(folder):
    if not folder.is_dir():
        raise ValueError("Expected a folder")
    for path in sorted(folder.iterdir()):
        if (
            path.is_file()
            and not path.is_symlink()
            and path.suffix.lower()
            in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        ):
            yield cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare diffusion edge rules on a local folder"
    )
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    cv2.setLogLevel(0)
    try:
        print(json.dumps(compare(inputs(args.folder)), indent=2))
    except (OSError, ValueError, cv2.error):
        parser.exit(1, "Check folder access and image formats. No report generated.\n")
