# Ultrasound text masking audit

**Team project · Varsha S Rao and collaborators**

Two fetal echo notebooks try to remove text by finding small bright shapes and filling the selected areas from nearby pixels. How often do the two methods select the same pixels?

## The masks agreed on 5.88% of their combined area

Across six grayscale panels, at least one of the two original rules selected 78,932 pixels. Both selected 4,641 of them. This intersection divided by the union measures agreement between the rules. It cannot tell us which pixels contained text.

| Selection | Pixels |
|---|---:|
| Fixed threshold only | 4,439 |
| Both rules | 4,641 |
| Otsu with dilation only | 69,852 |
| Neither rule | 789,001 |

The fixed rule changed 1.04% of all pixels. The Otsu rule with dilation changed 8.51%. A selected pixel can keep its original gray level after filling, so the audit measures both selection and actual changes.

## How much did dilation contribute?

The second notebook expands the mask once with a 3 × 3 square. This adds 38,008 pixels to the mask. To isolate this step, the audit also runs the same Otsu path with expansion turned off. This middle row is an added comparison.

| Rule | Selected | Changed | Share changed | Mean change in gray levels per changed pixel |
|---|---:|---:|---:|---:|
| Fixed threshold | 9,080 | 9,050 | 1.04% | 41.00 |
| Otsu before dilation | 36,485 | 36,411 | 4.20% | 30.33 |
| Otsu with dilation | 74,493 | 73,861 | 8.51% | 37.00 |

All shares use 867,933 pixels across the six panels. Mean change uses absolute differences on the 0–255 scale. The fixed and Otsu rules also use different filters and contour area limits, so their full difference cannot be attributed to dilation alone.

## Implementation and limits

The dense SIFT notebook applies a 4 × 4 white top-hat filter and a threshold of 40. It fills external contours with areas strictly between 5 and 180. The segmentation notebook uses a 5 × 5 filter, Otsu thresholding, contour areas strictly between 5 and 200, and dilation. Both use Telea inpainting with radius 2. The audit compares these functions in isolation on identical inputs.

The six input panels came from the original-image column of the saved ultrasound preprocessing figure. They are rendered copies. Display scaling can affect the filters. With OpenCV 5.1.0 both adapted functions matched the original masks and filled images pixel for pixel on all six panels. No changes occurred outside the masks.

No reference text masks were available. These results cannot establish text removal accuracy, preservation of anatomy or removal of identifying information. Keep all input images private.

## Reproduce the measurements

Use Python 3.12 and the repository dependencies. The default command checks the pooled counts and prints overlap statistics. To compute new counts, pass a private image folder outside the repository as the optional argument to text_masks.py. The script processes images in memory and prints totals only.

~~~bash
python -m pip install -r requirements.txt
python text_masks.py
python -m unittest -v
~~~

The saved summary contains no images or individual results. Repeating the original pixel comparison requires the private source panels.
