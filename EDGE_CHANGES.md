# Ultrasound preprocessing · How large were the edge changes?

**Team project · Varsha S Rao and collaborators**

## The outer eight pixels accounted for almost all of the difference

The original experiment compared two ways to handle image edges during smoothing. One treats opposite edges as neighbors. The other repeats the nearest edge value. Across six rendered panels, the outer eight pixels on each side covered **12.11% of the area** and accounted for **99.87% of the summed absolute difference**.

| Region | Pixels | Changed pixels | Sum of absolute differences | Mean difference among changed pixels |
|---|---:|---:|---:|---:|
| Border | 47,616 | 12,362 | 165,702 | 13.40 |
| Interior | 345,600 | 220 | 220 | 1.00 |

The border contained 98.25% of the 12,582 changed pixels. Every interior change was exactly one gray level. The interior had 220 changes adding up to 220 levels, and every nonzero difference contributes at least one level.

## How many pixels changed by at least a given amount?

At least 604 border pixels changed by two or more levels. The aggregate totals cannot determine the exact count. At a threshold of 14, at least 21 border pixels still qualify. At 15 the lower bound falls to zero, so the totals allow the possibility that no pixel changed by that much.

| Minimum change in gray levels | Possible border count | Possible interior count |
|---|---:|---:|
| 1 | 12,362 | 220 |
| 2 | 604 to 12,362 | 0 |
| 14 | 21 to 11,795 | 0 |
| 15 | 0 to 10,952 | 0 |
| 255 | 0 to 603 | 0 |

These ranges apply separately at each threshold. They describe what the saved counts and sums permit. They cannot recover a histogram or show where individual changes occurred.

## Method and limits

The [processing code](preprocess.py) compares 256 × 256 maps after diffusion and separate scaling to 8 bits, before local contrast enhancement. Each changed pixel contributes an integer from 1 to 255. The script checks the geometry and uses the integer totals in [recorded.json](recorded.json).

For a threshold t above one, start by allowing every changed pixel to contribute up to t − 1. Each pixel reaching t can add at most 256 − t more levels. Divide any excess sum by that capacity and round up for the lower bound. For the upper bound, reserve one level per changed pixel and divide the remainder by t − 1, rounding down. The result cannot exceed the number of changed pixels.

The six panels are rendered examples. Separate scaling can influence the result. The totals cannot establish whether either boundary rule preserves anatomy better or whether the effect extends to other images.

## Reproduce the analysis

From the existing ultrasound-preprocessing repository root, use Python 3.12 and the standard library.

```sh
python edge_changes.py
python -m unittest -v test_edge_changes
```

The output includes both regions at every threshold from 1 to 255. The script uses aggregate totals only. No images were loaded or reprocessed.
