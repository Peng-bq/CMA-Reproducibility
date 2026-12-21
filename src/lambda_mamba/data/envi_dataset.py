from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from spectral import envi
from torch.utils.data import Dataset


@dataclass(frozen=True)
class EnviScene:
    cube: np.ndarray
    labels: np.ndarray
    wavelength_nm: np.ndarray
    scene_id: str
    sensor_id: str
    metadata_source: str

    @classmethod
    def open(
        cls,
        cube_header: str | Path,
        cube_file: str | Path,
        label_header: str | Path,
        label_file: str | Path,
        *,
        scene_id: str,
        sensor_id: str,
    ) -> "EnviScene":
        cube_header = resolve_asset_path(cube_header)
        cube_file = resolve_asset_path(cube_file)
        label_header = resolve_asset_path(label_header)
        label_file = resolve_asset_path(label_file)

        image = envi.open(str(cube_header), str(cube_file))
        cube = image.open_memmap(interleave="bip", writable=False)
        label_image = envi.open(str(label_header), str(label_file))
        labels = np.asarray(label_image.open_memmap(interleave="bip", writable=False)).squeeze(-1)

        centers = image.bands.centers
        if centers is None:
            raise ValueError(f"No wavelength centers found in {cube_header}")
        wavelength_nm = np.asarray(centers, dtype=np.float32)

        if cube.ndim != 3 or labels.ndim != 2:
            raise ValueError(f"Expected HWC cube and HW labels, got {cube.shape} and {labels.shape}")
        if cube.shape[:2] != labels.shape:
            raise ValueError(f"Cube/label spatial mismatch: {cube.shape[:2]} != {labels.shape}")
        if cube.shape[2] != wavelength_nm.size:
            raise ValueError(f"Band/wavelength mismatch: {cube.shape[2]} != {wavelength_nm.size}")
        if not np.all(np.isfinite(wavelength_nm)):
            raise ValueError("Wavelength centers contain NaN or Inf")
        if not np.all(np.diff(wavelength_nm) > 0):
            raise ValueError("Wavelength centers must be strictly increasing")

        return cls(
            cube=cube,
            labels=labels,
            wavelength_nm=wavelength_nm,
            scene_id=scene_id,
            sensor_id=sensor_id,
            metadata_source=str(cube_header),
        )


def compute_band_statistics(
    cube: np.ndarray,
    coordinates: np.ndarray,
    *,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalization statistics from training center pixels only."""
    coordinates = np.asarray(coordinates, dtype=np.int64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2 or len(coordinates) == 0:
        raise ValueError("coordinates must be a non-empty [N, 2] array")
    spectra = np.asarray(cube[coordinates[:, 0], coordinates[:, 1], :], dtype=np.float64)
    mean = spectra.mean(axis=0)
    std = spectra.std(axis=0)
    std = np.maximum(std, eps)
    return mean.astype(np.float32), std.astype(np.float32)


class HyperspectralPatchDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        scene: EnviScene,
        coordinates: np.ndarray,
        *,
        patch_size: int,
        band_mean: np.ndarray,
        band_std: np.ndarray,
        split_id: str,
    ) -> None:
        if patch_size < 1 or patch_size % 2 != 1:
            raise ValueError("patch_size must be a positive odd integer")
        self.scene = scene
        self.coordinates = np.asarray(coordinates, dtype=np.int64)
        self.patch_size = patch_size
        self.radius = patch_size // 2
        self.band_mean = np.asarray(band_mean, dtype=np.float32)
        self.band_std = np.asarray(band_std, dtype=np.float32)
        self.split_id = split_id

        if self.band_mean.shape != scene.wavelength_nm.shape or self.band_std.shape != scene.wavelength_nm.shape:
            raise ValueError("Normalization statistics must have one value per band")
        if self.coordinates.ndim != 2 or self.coordinates.shape[1] != 2:
            raise ValueError("coordinates must have shape [N, 2]")

        self._padded = np.pad(
            scene.cube,
            ((self.radius, self.radius), (self.radius, self.radius), (0, 0)),
            mode="reflect",
        )

    def __len__(self) -> int:
        return len(self.coordinates)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row, col = self.coordinates[index]
        patch = np.asarray(
            self._padded[row : row + self.patch_size, col : col + self.patch_size, :],
            dtype=np.float32,
        ).copy()
        patch = (patch - self.band_mean[None, None, :]) / self.band_std[None, None, :]
        patch = np.ascontiguousarray(patch.transpose(2, 0, 1))
        label = int(self.scene.labels[row, col]) - 1
        if label < 0:
            raise ValueError("Background coordinates cannot be sampled")

        return {
            "x": torch.from_numpy(patch),
            "y": torch.tensor(label, dtype=torch.long),
            "wavelength_nm": torch.from_numpy(self.scene.wavelength_nm.copy()),
            "bandwidth_nm": None,
            "band_valid_mask": torch.ones(self.scene.wavelength_nm.size, dtype=torch.bool),
            "sample_id": f"{self.scene.scene_id}:{row}:{col}",
            "scene_id": self.scene.scene_id,
            "sensor_id": self.scene.sensor_id,
            "split_id": self.split_id,
            "metadata_source": self.scene.metadata_source,
        }


def collate_hyperspectral(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Left-pack variable-band samples and retain explicit validity masks."""
    max_bands = max(item["x"].shape[0] for item in batch)
    batch_size = len(batch)
    _, height, width = batch[0]["x"].shape
    x = torch.zeros(batch_size, max_bands, height, width, dtype=batch[0]["x"].dtype)
    wavelength = torch.zeros(batch_size, max_bands, dtype=torch.float32)
    valid_mask = torch.zeros(batch_size, max_bands, dtype=torch.bool)
    lengths = torch.empty(batch_size, dtype=torch.long)
    for index, item in enumerate(batch):
        length = item["x"].shape[0]
        x[index, :length] = item["x"]
        wavelength[index, :length] = item["wavelength_nm"]
        valid_mask[index, :length] = item["band_valid_mask"]
        lengths[index] = int(item["band_valid_mask"].sum())
    return {
        "x": x,
        "y": torch.stack([item["y"] for item in batch]),
        "wavelength_nm": wavelength,
        "bandwidth_nm": None,
        "band_valid_mask": valid_mask,
        "lengths": lengths,
        "sample_id": [item["sample_id"] for item in batch],
        "scene_id": [item["scene_id"] for item in batch],
        "sensor_id": [item["sensor_id"] for item in batch],
        "split_id": [item["split_id"] for item in batch],
        "metadata_source": [item["metadata_source"] for item in batch],
    }
