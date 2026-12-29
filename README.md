# Ultrasound preprocessing and image boundaries

**Team project · Varsha S Rao and collaborators**

Two ultrasound notebooks prepare pixels for different tasks. One produces a three-channel tensor for a convolutional model. The other smooths speckle before standardizing the image. This review asks how the second pipeline handles pixels at opposite edges.

## What changed near the edge?

The original diffusion code uses circular shifts. The first and last columns become neighbors, as do the first and last rows. A second implementation repeats the nearest edge value, making the outward intensity difference zero. The comparison holds all other steps fixed.

| Region | Pixels compared | Changed | Share changed | Mean absolute difference |
|---|---:|---:|---:|---:|
| Outer eight pixels | 47,616 | 12,362 | 25.9619% | 3.4800 |
| Interior | 345,600 | 220 | 0.0637% | 0.0006 |

These are new measurements on six rendered input panels from the saved ultrasound notebook. They use the 8-bit images after diffusion and separate min–max scaling, before local contrast enhancement. A change means any difference of at least one gray level. Mean absolute difference includes unchanged pixels. Global variance estimates and scaling can also affect interior pixels.

The notebook found 47 files and rendered six input examples. The diffusion notebook had no saved measurements. These six panels are display copies and may differ from the original scans. The experiment measures numerical sensitivity to one implementation choice. It cannot establish anatomical fidelity, diagnostic performance or a preferred boundary rule.

## Two processing paths

- **CNN input** uses contrast-limited adaptive histogram equalization (CLAHE), a 3 × 3 Gaussian filter and area interpolation to 224 × 224. It scales values to [0, 1] and repeats grayscale across three channels.
- **Diffusion input** crops 10% from each side and resizes to 256 × 256. It applies 15 iterations of the notebook's speckle reducing anisotropic diffusion (SRAD) formula at a time step of 0.15. It then rescales to 8 bits, applies CLAHE and a 5 × 5 Gaussian filter, and standardizes the output per image. The default is the original wrap rule. The replicate option is an added comparison.

The pipelines have different output sizes and scales. The table compares only the two edge settings within the diffusion pipeline. Cropping can remove useful anatomy and cannot guarantee removal of identifying text.

## Run locally

Use Python 3.12. Install the dependencies and run the tests. The optional last command expects a local folder of authorized, de-identified images outside the repository.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python preprocess.py /path/to/images
```

The command reads single-frame PNG, JPEG, BMP and TIFF files directly inside the folder as 8-bit grayscale. It skips subfolders and symbolic links. It prints only aggregate statistics. The Python functions return arrays in memory. No images or per-image measurements are saved.

## Verification and scope

On all six input panels, the adapted CNN output, the original diffusion path's 8-bit map and its standardized output matched the corresponding original notebook functions exactly. Eight tests cover the saved counts, numerical bounds, both edge rules and invalid inputs.

The repository includes code, tests, dependencies and aggregate results. It excludes notebook outputs, identifying information, source images, individual measurements and model weights. The bundled totals can be checked without access to the private inputs. Running on another folder will produce new results.
