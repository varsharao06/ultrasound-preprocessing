# Ultrasound augmentation audit

**Team project by Varsha S Rao and collaborators**

How does a small brightness adjustment affect highlights in ultrasound previews? A separate notebook demonstrates a horizontal flip, a 10° rotation and a contrast and brightness adjustment. This audit applies each transformation independently and counts the effects.

## Where highlights disappear

The original adjustment multiplies each 8-bit value by 1.1 and adds 10. OpenCV rounds and limits the result to 255. The 33 input levels from 223 through 255 all become white. A pixel at 222 becomes 254. Black moves from 0 to 10.

| Across six grayscale panels | Pixels | Share |
|---|---:|---:|
| Pure black before adjustment | 247,172 | 28.48% |
| White before adjustment | 1,274 | 0.15% |
| Newly white | 115,412 | 13.30% |
| White after adjustment | 116,686 | 13.44% |
| All pixels | 867,933 | 100% |

The newly white count includes only inputs below 255. The two white counts add up before rounding. The percentages pool pixels across panels of different widths. Highlights that become identical cannot be separated by reversing the brightness formula.

## Rotation and reflection

The notebook rotates each image 10° about its integer center, keeps its dimensions and fills the exposed edges by reflection. The audit repeats the same rotation with zero fill. It estimates which output pixels need information beyond the original frame by rotating a floating-point array of ones with zero fill. A value below one indicates that part of the interpolation came from outside.

| Comparison | Default with IPP | IPP disabled |
|---|---:|---:|
| Output pixels estimated to sample beyond the frame | 66,378 | 66,378 |
| Of those, different with reflection versus zero fill | 38,764 | 38,764 |
| Differences among the remaining 801,555 pixels | 43 | 0 |
| Largest difference in that interior, gray levels | 1 | 0 |

IPP is Intel Integrated Performance Primitives, an optional OpenCV acceleration library. The small interior differences disappeared when IPP was disabled on the review machine. The floating-point coverage estimate and the 8-bit image transform can use different numerical paths. This comparison does not establish a universal rounding rule or a preferred border policy.

Flipping twice restored all six previews exactly. A single flip still reverses left and right. Check orientation-dependent labels before using mirrored examples. If masks or landmarks accompany images, apply the same geometry to those annotations and use nearest-neighbor sampling for categorical masks.

## Evidence and limits

The augmentation notebook displays one example and reports no aggregate scores. The counts here are new measurements on six grayscale input panels from a separate saved preprocessing figure, the same panels used in the earlier boundary audit. They are rendered previews. Their pixel intensities may differ from the original scans and include background and display content.

Each of the three adapted operations matched the original notebook function pixel for pixel on all six panels with the default settings. This checks the implementation on those inputs. It does not establish anatomical fidelity, diagnostic performance or benefits for model training. No patient-level conclusions or model comparisons are possible.

## Run and verify

This extension uses the existing ultrasound-preprocessing repository and its pinned dependencies. Run the commands from the repository root. Use Python 3.12 and a separate directory of authorized, de-identified images. Keep the inputs outside version control.

~~~sh
python -m pip install -r requirements.txt
python -m unittest -v
python augmentation.py /path/to/images
python augmentation.py /path/to/images --no-ipp
~~~

The command uses the existing grayscale loader. It reads supported files directly inside the folder and ignores symbolic links and subfolders. Each run prints pooled JSON counts and the IPP setting. Builds without the IPP interface report null. New inputs and different OpenCV builds can yield different totals.

The added tests cover 8-bit values, flip direction, input preservation, the rotation footprint, aggregate arithmetic, the recorded comparison and error handling. They require no medical images. The audit files include no scans, transformed images, identifiers, private paths, weights or individual results.
