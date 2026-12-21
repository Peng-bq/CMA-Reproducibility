"""Prepare the standard 204-band Salinas scene as audited ENVI files."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from spectral import envi


CUBE_SHA256 = "5ec1c0d22f56d18ecd336f8e35735863c0f160682e04e0c18ef3f89a3334d87d"
LABEL_SHA256 = "ecfab4d31ef5553f097943235d8ea502038eb4a2067b2ad10b33e37c949955e2"
SOURCE_REVISION = "0e288376b6b310b70039d6224a8db3b4dd8ad757"
SOURCE_REPOSITORY = "wefab/Hyperspectral_Image_Dataset"
IDENTICAL_MIRROR = "danaroth/salinas@fc368ffdddd47bed4a3266218f5d315fafd49cb3"
USGS_ITEM_ID = "5807a2a2e4b0841e59e3a18d"
ORIGINAL_BAND_COUNT = 224


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def retained_band_indices_1based() -> list[int]:
    """Return the conventional Salinas bands after removing 20 absorption bands."""
    removed = set(range(108, 113)) | set(range(154, 168)) | {224}
    retained = [index for index in range(1, ORIGINAL_BAND_COUNT + 1) if index not in removed]
    if len(retained) != 204:
        raise AssertionError(f"Expected 204 retained bands, got {len(retained)}")
    return retained


def stable_wavelength_permutation(wavelength: np.ndarray) -> np.ndarray:
    """Return a deterministic ascending permutation for band-aligned arrays."""
    wavelength = np.asarray(wavelength, dtype=np.float64)
    if wavelength.ndim != 1 or wavelength.size == 0:
        raise ValueError("wavelength must be a non-empty one-dimensional vector")
    if not np.all(np.isfinite(wavelength)):
        raise ValueError("wavelength contains NaN or Inf")
    return np.argsort(wavelength, kind="stable")


def read_usgs_vector(path: Path, expected: int = ORIGINAL_BAND_COUNT) -> np.ndarray:
    values: list[float] = []
    for line in path.read_text(encoding="utf-8", errors="strict").splitlines():
        try:
            values.append(float(line.strip()))
        except ValueError:
            continue
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (expected,):
        raise ValueError(f"Expected {expected} numeric values in {path}, got {result.shape}")
    return result


def load_single_array(path: Path, key: str) -> np.ndarray:
    payload = loadmat(path)
    if key not in payload:
        visible = sorted(name for name in payload if not name.startswith("__"))
        raise KeyError(f"Expected {key!r} in {path}; found {visible}")
    return np.asarray(payload[key])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube-mat", type=Path, required=True)
    parser.add_argument("--label-mat", type=Path, required=True)
    parser.add_argument("--wavelength-file", type=Path, required=True)
    parser.add_argument("--fwhm-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    for path in (args.cube_mat, args.label_mat, args.wavelength_file, args.fwhm_file):
        if not path.is_file():
            raise FileNotFoundError(path)
    source_hashes = {
        "cube_mat": sha256_file(args.cube_mat),
        "label_mat": sha256_file(args.label_mat),
        "wavelength_file": sha256_file(args.wavelength_file),
        "fwhm_file": sha256_file(args.fwhm_file),
    }
    if source_hashes["cube_mat"] != CUBE_SHA256:
        raise ValueError("Salinas cube SHA-256 does not match the pinned upstream artifact")
    if source_hashes["label_mat"] != LABEL_SHA256:
        raise ValueError("Salinas label SHA-256 does not match the pinned upstream artifact")

    cube = load_single_array(args.cube_mat, "salinas_corrected")
    labels = load_single_array(args.label_mat, "salinas_gt")
    if cube.shape != (512, 217, 204) or labels.shape != (512, 217):
        raise ValueError(f"Unexpected Salinas shapes: cube={cube.shape}, labels={labels.shape}")
    if cube.dtype != np.int16 or labels.dtype != np.uint8:
        raise ValueError(f"Unexpected Salinas dtypes: cube={cube.dtype}, labels={labels.dtype}")
    class_ids = np.unique(labels)
    if not np.array_equal(class_ids, np.arange(17, dtype=class_ids.dtype)):
        raise ValueError(f"Expected labels 0..16, got {class_ids.tolist()}")

    wavelength_um = read_usgs_vector(args.wavelength_file)
    fwhm_um = read_usgs_vector(args.fwhm_file)
    if not np.all(fwhm_um > 0):
        raise ValueError("USGS AVIRIS FWHM values must be positive")
    retained_native = retained_band_indices_1based()
    retained_zero = np.asarray(retained_native, dtype=np.int64) - 1
    native_wavelength_nm = wavelength_um[retained_zero] * 1000.0
    native_fwhm_nm = fwhm_um[retained_zero] * 1000.0
    native_nonincreasing = np.flatnonzero(np.diff(native_wavelength_nm) <= 0)
    wavelength_order = stable_wavelength_permutation(native_wavelength_nm)
    wavelength_nm = native_wavelength_nm[wavelength_order]
    fwhm_nm = native_fwhm_nm[wavelength_order]
    source_band_indices = np.asarray(retained_native, dtype=np.int64)[wavelength_order]
    cube = np.take(cube, wavelength_order, axis=2)
    if wavelength_nm.shape != (cube.shape[2],):
        raise AssertionError("Retained wavelength count does not match the corrected cube")
    if not np.all(np.diff(wavelength_nm) > 0):
        raise ValueError("Sorted USGS AVIRIS wavelength centers are not unique and increasing")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cube_header = output_dir / "Salinas_corrected.hdr"
    label_header = output_dir / "Salinas_gt.hdr"
    expected_outputs = (
        cube_header,
        output_dir / "Salinas_corrected.bsq",
        label_header,
        output_dir / "Salinas_gt.bsq",
        output_dir / "provenance.json",
    )
    existing = [path for path in expected_outputs if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing prepared outputs: {existing}")

    cube_metadata = {
        "description": "Salinas corrected scene with standard 204 retained AVIRIS bands",
        "sensor type": "AVIRIS-Classic",
        "wavelength units": "Nanometers",
        "wavelength": [f"{value:.6f}" for value in wavelength_nm],
        "fwhm": [f"{value:.6f}" for value in fwhm_nm],
        "source band indices": [str(value) for value in source_band_indices],
    }
    envi.save_image(
        str(cube_header),
        cube,
        dtype=np.int16,
        interleave="bsq",
        byteorder=0,
        ext=".bsq",
        metadata=cube_metadata,
        force=False,
    )
    envi.save_image(
        str(label_header),
        labels,
        dtype=np.uint8,
        interleave="bsq",
        byteorder=0,
        ext=".bsq",
        metadata={"description": "Salinas 16-class ground truth; zero denotes background"},
        force=False,
    )

    prepared_hashes = {
        path.name: sha256_file(path)
        for path in expected_outputs[:4]
    }
    class_counts = {
        str(class_id): int(np.sum(labels == class_id))
        for class_id in range(17)
    }
    provenance = {
        "dataset": "Salinas",
        "sensor": "AVIRIS-Classic",
        "cube_shape": list(cube.shape),
        "label_shape": list(labels.shape),
        "class_counts": class_counts,
        "source_repository": SOURCE_REPOSITORY,
        "source_revision": SOURCE_REVISION,
        "identical_hash_verified_mirror": IDENTICAL_MIRROR,
        "source_hashes": source_hashes,
        "usgs_spectral_library_item_id": USGS_ITEM_ID,
        "calibration_note": (
            "AVIRIS 1998 channel centers and FWHM from USGS Spectral Library Version 7. "
            "The official detector-order wavelength vector contains overlap resets; after the "
            "standard Salinas band removal, all band-aligned arrays are stably sorted by center "
            "wavelength before training."
        ),
        "removed_original_bands_1based": [
            value for value in range(1, ORIGINAL_BAND_COUNT + 1) if value not in retained_native
        ],
        "retained_original_bands_1based_in_output_order": source_band_indices.tolist(),
        "spectral_order": "stable_ascending_center_wavelength",
        "native_retained_nonincreasing_pairs_1based": [
            [int(index + 1), int(index + 2)] for index in native_nonincreasing
        ],
        "wavelength_nm_min": float(wavelength_nm.min()),
        "wavelength_nm_max": float(wavelength_nm.max()),
        "prepared_hashes": prepared_hashes,
    }
    (output_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    image = envi.open(str(cube_header), str(output_dir / "Salinas_corrected.bsq"))
    if image.shape != cube.shape or len(image.bands.centers or []) != cube.shape[2]:
        raise RuntimeError("Prepared ENVI cube failed its read-back audit")
    print(json.dumps({"status": "completed", "output": str(output_dir), **provenance}))


if __name__ == "__main__":
    main()
