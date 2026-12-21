# Dataset preparation

| Scene | Bands / classes | Dataset configuration | Patch |
|---|---|---|---:|
| WHU-Hi HanChuan | 274 / 16 | `configs/dataset/whu_hi_hanchuan.yaml` | 11 (CM/SF), 7 (SSRN) |
| WHU-Hi HongHu | 270 / 22 | `configs/dataset/whu_hi_honghu.yaml` | 11 (CM/SF), 7 (SSRN) |
| Salinas corrected | 204 / 16 | `configs/dataset/salinas_aviris.yaml` | 11 (CM/SF), 7 (SSRN) |

WHU-Hi is described by its original provider at http://rsidea.whu.edu.cn/resource_WHUHi_sharing.htm. Salinas is described in the original hyperspectral dataset collection at https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes. Check the provider's current terms. Access to a mirror is not evidence of redistribution permission.

Match the `directory`, cube header/file, label header/file, scene ID and sensor ID fields in the included YAMLs. Supply ENVI cubes with wavelength centers and class labels. `src/lambda_mamba/data/envi_dataset.py` validates strictly increasing wavelengths and aligned shapes, computes band statistics using training center pixels, subtracts the training mean/divides by its standard deviation, and extracts reflect-padded patches. Keep the original band order and normalization inputs.

For Salinas, `scripts/prepare_salinas_envi.py` preserves the historical corrected 204-band conversion, retained original-band indices, stable wavelength sorting, source hashes and USGS wavelength/FWHM inputs. Its `--help` lists required inputs; it performs no download. Original source mirror identity is recorded in the script. Supply matching MAT files and wavelength/FWHM resources separately; do not reorder an already prepared archive again.

The spatial sampling configuration uses 20/10/256 centers per class and the original buffered splits. `scripts/build_independent_spatial_replication_splits.py` and `src/lambda_mamba/data/spatial_splits.py` retain split construction/auditing. Historical result reproduction loads the sealed split NPZs and checks their digests instead of generating new splits. SF/SSRN split files are not interchangeable with CenterMamba split files.

`FixedGridSpectralCorruptionDataset` first applies the original deterministic compact-removal operation and restores retained bands to canonical positions, filling missing normalized channels with zero. Its RNG derives masks from the supplied seed, sample ID, corruption type and severity. Held-out masks come from the original realistic-degradation manifest, not from an approximate recreation of band intervals. The original descriptor helper's wavelength and minimum-observation checks remain in place.

No real cubes, labels, split arrays, cached features or normalization arrays are included. All examples generate disposable synthetic data in memory.
