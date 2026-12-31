"""Bound the number of 8-bit differences reaching each gray-level threshold."""

import json
from pathlib import Path

SOURCE = Path(__file__).with_name("recorded.json")


def bounds(changed, total, threshold):
    """Return inclusive count bounds given nonzero differences and their sum."""
    if any(type(x) is not int for x in (changed, total, threshold)):
        raise ValueError("Counts and threshold must be integers")
    if not (0 <= changed <= total <= 255 * changed and 1 <= threshold <= 255):
        raise ValueError("Infeasible 8-bit counts or threshold")
    if threshold == 1:
        return changed, changed
    # If every change fell below the threshold, each could contribute at most t-1.
    excess = max(0, total - (threshold - 1) * changed)
    capacity = 256 - threshold
    lower = (excess + capacity - 1) // capacity
    # After allowing one level per changed pixel, each qualifying pixel costs t-1 more.
    upper = min(changed, (total - changed) // (threshold - 1))
    return lower, upper


def analyze(record):
    n, width = record["images"], record["border_width"]
    if type(n) is not int or n < 1 or type(width) is not int or not 1 <= width < 128:
        raise ValueError("Expected images with a nonempty border and interior")
    interior = n * (256 - 2 * width) ** 2
    sizes = {"border": n * 256**2 - interior, "interior": interior}
    regions = {}
    for key, pixels in sizes.items():
        row = record[key]
        c, s = row["changed"], row["absolute_sum"]
        bounds(c, s, 1)
        if type(row["pixels"]) is not int or row["pixels"] != pixels or c > pixels:
            raise ValueError("Counts disagree with the 256 by 256 output geometry")
        regions[key] = {
            "pixels": pixels,
            "changed": c,
            "absolute_sum": s,
            "mean_when_changed": s / c if c else None,
            "bounds": {t: bounds(c, s, t) for t in range(1, 256)},
        }
    shares = {}
    for field in ("pixels", "changed", "absolute_sum"):
        denominator = sum(row[field] for row in regions.values())
        shares[field] = (
            100 * regions["border"][field] / denominator if denominator else None
        )
    return {"border_percent": shares, "regions": regions}


def audit():
    return analyze(json.loads(SOURCE.read_text(encoding="utf-8")))


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
