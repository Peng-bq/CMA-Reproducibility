"""Deterministic, training-free reconstructions for fixed-grid missing spectra."""
from __future__ import annotations

from typing import Any, Literal

import torch
from torch.utils.data import Dataset

from .corruptions import SpectralCorruptionDataset

ImputationMode = Literal["linear", "nearest"]


def reconstruct_to_canonical_grid(
    observed_x: torch.Tensor,
    observed_wavelength_nm: torch.Tensor,
    canonical_wavelength_nm: torch.Tensor,
    *,
    mode: ImputationMode,
    band_mean: torch.Tensor | None = None,
    band_std: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reconstruct normalized spectral planes without any learned parameters.

    Interpolation occurs in raw-reflectance space. The optional normalisation
    statistics are the training-only statistics of the paired backbone run.
    """
    if mode not in {"linear", "nearest"}:
        raise ValueError(f"Unsupported imputation mode: {mode}")
    observed_wavelength_nm = observed_wavelength_nm.float()
    canonical_wavelength_nm = canonical_wavelength_nm.float().to(observed_wavelength_nm.device)
    if observed_x.ndim < 2 or observed_x.shape[0] != len(observed_wavelength_nm):
        raise ValueError("observed_x must begin with the observed-band dimension")
    if len(observed_wavelength_nm) < 2 or not torch.all(observed_wavelength_nm[1:] > observed_wavelength_nm[:-1]):
        raise ValueError("At least two strictly increasing observed wavelengths are required")
    if len(canonical_wavelength_nm) < 2 or not torch.all(canonical_wavelength_nm[1:] > canonical_wavelength_nm[:-1]):
        raise ValueError("Canonical wavelengths must be strictly increasing")
    if (band_mean is None) != (band_std is None):
        raise ValueError("band_mean and band_std must be provided together")

    positions = torch.searchsorted(canonical_wavelength_nm, observed_wavelength_nm)
    if torch.any(positions >= len(canonical_wavelength_nm)) or not torch.allclose(
        canonical_wavelength_nm.index_select(0, positions), observed_wavelength_nm, atol=1e-3, rtol=0.0
    ):
        raise ValueError("Observed wavelengths must belong to the canonical grid")

    values = observed_x.float()
    mean = std = None
    if band_mean is not None:
        mean = band_mean.float().to(values.device)
        std = band_std.float().to(values.device)
        if mean.shape != canonical_wavelength_nm.shape or std.shape != canonical_wavelength_nm.shape or not torch.all(std > 0):
            raise ValueError("Invalid training normalisation statistics")
        view_shape = (-1,) + (1,) * (values.ndim - 1)
        values = values * std.index_select(0, positions).view(view_shape) + mean.index_select(0, positions).view(view_shape)

    right = torch.searchsorted(observed_wavelength_nm, canonical_wavelength_nm).clamp(max=len(observed_wavelength_nm) - 1)
    left = (right - 1).clamp(min=0)
    if mode == "linear":
        left_wavelength = observed_wavelength_nm.index_select(0, left)
        right_wavelength = observed_wavelength_nm.index_select(0, right)
        denominator = right_wavelength - left_wavelength
        weight = torch.where(
            denominator > 0,
            (canonical_wavelength_nm - left_wavelength) / denominator.clamp_min(torch.finfo(canonical_wavelength_nm.dtype).eps),
            torch.zeros_like(canonical_wavelength_nm),
        ).clamp(0.0, 1.0).to(values.dtype)
        view_shape = (len(canonical_wavelength_nm),) + (1,) * (values.ndim - 1)
        reconstructed = values.index_select(0, left) + weight.view(view_shape) * (values.index_select(0, right) - values.index_select(0, left))
    else:
        left_distance = (canonical_wavelength_nm - observed_wavelength_nm.index_select(0, left)).abs()
        right_distance = (observed_wavelength_nm.index_select(0, right) - canonical_wavelength_nm).abs()
        nearest = torch.where(right_distance < left_distance, right, left)
        reconstructed = values.index_select(0, nearest)

    if mean is not None:
        view_shape = (-1,) + (1,) * (reconstructed.ndim - 1)
        reconstructed = (reconstructed - mean.view(view_shape)) / std.view(view_shape)
    return reconstructed.to(dtype=observed_x.dtype)


class DeterministicImputationDataset(Dataset[dict[str, Any]]):
    """Apply a fixed corruption and then reconstruct with linear or nearest fill."""

    def __init__(
        self,
        dataset: Dataset,
        *,
        canonical_wavelength_nm: torch.Tensor,
        band_mean: torch.Tensor,
        band_std: torch.Tensor,
        corruption: str,
        severity: float,
        seed: int,
        mode: ImputationMode,
    ) -> None:
        self.compact = SpectralCorruptionDataset(dataset, corruption=corruption, severity=severity, seed=seed)
        self.canonical_wavelength_nm = canonical_wavelength_nm.float().clone()
        self.band_mean = band_mean.float().clone()
        self.band_std = band_std.float().clone()
        self.mode = mode
        self.corruption = corruption
        self.severity = severity

    def __len__(self) -> int:
        return len(self.compact)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = dict(self.compact[index])
        observed = item["wavelength_nm"]
        positions = torch.searchsorted(self.canonical_wavelength_nm, observed)
        observed_mask = torch.zeros(len(self.canonical_wavelength_nm), dtype=torch.bool)
        observed_mask[positions] = True
        item["x"] = reconstruct_to_canonical_grid(
            item["x"], observed, self.canonical_wavelength_nm, mode=self.mode,
            band_mean=self.band_mean, band_std=self.band_std,
        )
        item["wavelength_nm"] = self.canonical_wavelength_nm.clone()
        item["band_valid_mask"] = torch.ones(len(self.canonical_wavelength_nm), dtype=torch.bool)
        item["band_observed_mask"] = observed_mask
        item["sample_id"] = f"{item['sample_id']}:imputed_{self.mode}"
        item["corruption_representation"] = f"canonical_grid_{self.mode}_imputation"
        return item