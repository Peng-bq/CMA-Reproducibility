from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class GaussianSensorResponse:
    source_wavelength_nm: np.ndarray
    center_wavelength_nm: np.ndarray
    bandwidth_nm: np.ndarray
    weights: np.ndarray
    name: str


def build_gaussian_sensor_response(
    source_wavelength_nm: np.ndarray,
    *,
    name: str,
    segments: list[dict[str, float]],
) -> GaussianSensorResponse:
    """Build normalized Gaussian spectral-response rows on a source wavelength grid."""
    source = np.asarray(source_wavelength_nm, dtype=np.float64)
    if source.ndim != 1 or len(source) < 2 or not np.all(np.diff(source) > 0):
        raise ValueError("source_wavelength_nm must be a strictly increasing one-dimensional grid")
    if not name:
        raise ValueError("sensor response name cannot be empty")
    if not segments:
        raise ValueError("at least one response segment is required")

    centers: list[np.ndarray] = []
    bandwidths: list[np.ndarray] = []
    for segment in segments:
        start = float(segment["start_nm"])
        stop = float(segment["stop_nm"])
        spacing = float(segment["spacing_nm"])
        fwhm = float(segment["fwhm_nm"])
        if not source[0] <= start <= stop <= source[-1]:
            raise ValueError(f"response segment [{start}, {stop}] lies outside the source grid")
        if spacing <= 0 or fwhm <= 0:
            raise ValueError("spacing_nm and fwhm_nm must be positive")
        segment_centers = np.arange(start, stop + spacing * 1e-6, spacing, dtype=np.float64)
        centers.append(segment_centers)
        bandwidths.append(np.full(segment_centers.shape, fwhm, dtype=np.float64))

    center = np.concatenate(centers)
    bandwidth = np.concatenate(bandwidths)
    if len(center) < 8 or not np.all(np.diff(center) > 0):
        raise ValueError("combined response centers must be strictly increasing and contain at least eight bands")
    sigma = bandwidth / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    weights = np.exp(-0.5 * ((source[None, :] - center[:, None]) / sigma[:, None]) ** 2)
    weights /= weights.sum(axis=1, keepdims=True)
    return GaussianSensorResponse(
        source_wavelength_nm=source.astype(np.float32),
        center_wavelength_nm=center.astype(np.float32),
        bandwidth_nm=bandwidth.astype(np.float32),
        weights=weights.astype(np.float32),
        name=name,
    )


def compute_response_statistics(
    cube: np.ndarray,
    coordinates: np.ndarray,
    response: GaussianSensorResponse,
    *,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute train-only normalization statistics after applying a sensor response."""
    coordinates = np.asarray(coordinates, dtype=np.int64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2 or len(coordinates) == 0:
        raise ValueError("coordinates must be a non-empty [N, 2] array")
    spectra = np.asarray(cube[coordinates[:, 0], coordinates[:, 1], :], dtype=np.float64)
    if spectra.shape[1] != response.weights.shape[1]:
        raise ValueError("cube bands do not match the response source grid")
    virtual = spectra @ response.weights.astype(np.float64).T
    mean = virtual.mean(axis=0)
    std = np.maximum(virtual.std(axis=0), eps)
    return mean.astype(np.float32), std.astype(np.float32)


class VirtualSensorDataset(Dataset[dict[str, Any]]):
    """Apply a fixed spectral-response function to normalized hyperspectral patches."""

    def __init__(
        self,
        dataset: Dataset,
        *,
        response: GaussianSensorResponse,
        source_mean: np.ndarray,
        source_std: np.ndarray,
        response_mean: np.ndarray,
        response_std: np.ndarray,
    ) -> None:
        self.dataset = dataset
        self.response = response
        self.source_mean = torch.as_tensor(source_mean, dtype=torch.float32)
        self.source_std = torch.as_tensor(source_std, dtype=torch.float32)
        self.response_mean = torch.as_tensor(response_mean, dtype=torch.float32)
        self.response_std = torch.as_tensor(response_std, dtype=torch.float32)
        self.weights = torch.from_numpy(response.weights.copy())
        self.center_wavelength_nm = torch.from_numpy(response.center_wavelength_nm.copy())
        self.bandwidth_nm = torch.from_numpy(response.bandwidth_nm.copy())

        source_count = len(response.source_wavelength_nm)
        target_count = len(response.center_wavelength_nm)
        if self.source_mean.shape != (source_count,) or self.source_std.shape != (source_count,):
            raise ValueError("source normalization statistics must match the response source grid")
        if self.response_mean.shape != (target_count,) or self.response_std.shape != (target_count,):
            raise ValueError("response normalization statistics must match the response target grid")
        if not torch.all(self.source_std > 0) or not torch.all(self.response_std > 0):
            raise ValueError("normalization standard deviations must be positive")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = dict(self.dataset[index])
        x = item["x"].float()
        wavelength = item["wavelength_nm"].float()
        expected = torch.from_numpy(self.response.source_wavelength_nm)
        if x.shape[0] != len(expected) or not torch.allclose(wavelength, expected, atol=1e-3, rtol=0.0):
            raise ValueError("dataset sample does not match the response source wavelength grid")

        source_mean = self.source_mean.view(-1, 1, 1)
        source_std = self.source_std.view(-1, 1, 1)
        raw = x * source_std + source_mean
        virtual = torch.einsum("mb,bhw->mhw", self.weights, raw)
        virtual = (virtual - self.response_mean.view(-1, 1, 1)) / self.response_std.view(-1, 1, 1)

        item["x"] = virtual.to(dtype=item["x"].dtype)
        item["wavelength_nm"] = self.center_wavelength_nm.clone()
        item["bandwidth_nm"] = self.bandwidth_nm.clone()
        item["band_valid_mask"] = torch.ones(len(self.center_wavelength_nm), dtype=torch.bool)
        item["sample_id"] = f"{item['sample_id']}:virtual_sensor:{self.response.name}"
        item["sensor_id"] = f"virtual:{self.response.name}"
        item["metadata_source"] = f"gaussian_response:{self.response.name}"
        return item
