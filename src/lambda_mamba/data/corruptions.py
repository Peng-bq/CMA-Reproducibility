from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class SpectralCorruptionDataset(Dataset[dict[str, Any]]):
    """Deterministically remove bands and physically compact the sequence."""

    def __init__(
        self,
        dataset: Dataset,
        *,
        corruption: str,
        severity: float,
        seed: int,
        minimum_bands: int = 8,
    ) -> None:
        if corruption not in {"random_drop", "contiguous_drop"}:
            raise ValueError(f"Unsupported corruption: {corruption}")
        if not 0 < severity < 1:
            raise ValueError("severity must be in (0, 1)")
        self.dataset = dataset
        self.corruption = corruption
        self.severity = severity
        self.seed = seed
        self.minimum_bands = minimum_bands

    def __len__(self) -> int:
        return len(self.dataset)

    def _rng(self, sample_id: str) -> np.random.Generator:
        key = f"{self.seed}|{sample_id}|{self.corruption}|{self.severity}".encode("utf-8")
        derived = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
        return np.random.default_rng(derived)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = dict(self.dataset[index])
        wavelength = item["wavelength_nm"].numpy()
        count = len(wavelength)
        rng = self._rng(item["sample_id"])

        if self.corruption == "random_drop":
            keep_count = max(self.minimum_bands, int(round(count * (1.0 - self.severity))))
            keep_indices = np.sort(rng.choice(count, size=keep_count, replace=False))
        else:
            span = float(wavelength[-1] - wavelength[0])
            drop_span = span * self.severity
            start = rng.uniform(float(wavelength[0]), float(wavelength[-1] - drop_span))
            keep_indices = np.flatnonzero((wavelength < start) | (wavelength > start + drop_span))
            if len(keep_indices) < self.minimum_bands:
                raise ValueError("Contiguous corruption left too few bands")

        indices = torch.as_tensor(keep_indices, dtype=torch.long)
        item["x"] = item["x"].index_select(0, indices)
        item["wavelength_nm"] = item["wavelength_nm"].index_select(0, indices)
        item["band_valid_mask"] = torch.ones(len(indices), dtype=torch.bool)
        item["sample_id"] = f"{item['sample_id']}:{self.corruption}:{self.severity}"
        return item


class FixedGridSpectralCorruptionDataset(Dataset[dict[str, Any]]):
    """Apply compact band removal, then restore canonical positions with normalized zeros."""

    def __init__(
        self,
        dataset: Dataset,
        *,
        corruption: str,
        severity: float,
        seed: int,
        minimum_bands: int = 8,
    ) -> None:
        self.dataset = dataset
        self.compact = SpectralCorruptionDataset(
            dataset,
            corruption=corruption,
            severity=severity,
            seed=seed,
            minimum_bands=minimum_bands,
        )
        self.corruption = corruption
        self.severity = severity

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        canonical = dict(self.dataset[index])
        compact = self.compact[index]
        canonical_wavelength = canonical["wavelength_nm"]
        positions = torch.searchsorted(canonical_wavelength, compact["wavelength_nm"])
        if torch.any(positions >= len(canonical_wavelength)) or not torch.allclose(
            canonical_wavelength.index_select(0, positions), compact["wavelength_nm"], atol=1e-3, rtol=0.0
        ):
            raise ValueError("Compacted wavelengths are not members of the canonical grid")
        fixed_x = torch.zeros_like(canonical["x"])
        fixed_x.index_copy_(0, positions, compact["x"])
        valid_mask = torch.zeros(len(canonical_wavelength), dtype=torch.bool)
        valid_mask.index_fill_(0, positions, True)
        canonical["x"] = fixed_x
        canonical["band_valid_mask"] = valid_mask
        canonical["sample_id"] = f"{canonical['sample_id']}:{self.corruption}:{self.severity}:fixed_grid"
        canonical["corruption_representation"] = "canonical_grid_normalized_zero_fill"
        return canonical


class PairedSpectralCorruptionDataset(Dataset[dict[str, Any]]):
    """Return matched clean/corrupted views without interpolating missing bands."""

    def __init__(self, dataset: Dataset, *, corruptions: list[dict[str, Any]], seed: int) -> None:
        if not corruptions:
            raise ValueError("at least one corruption specification is required")
        self.dataset = dataset
        self.corruption_specs = [dict(spec) for spec in corruptions]
        self.corrupted = [
            SpectralCorruptionDataset(
                dataset,
                corruption=str(spec["type"]),
                severity=float(spec["severity"]),
                seed=seed,
            )
            for spec in self.corruption_specs
        ]

    def __len__(self) -> int:
        return len(self.dataset) * len(self.corrupted)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample_index = index // len(self.corrupted)
        corruption_index = index % len(self.corrupted)
        return {
            "clean": self.dataset[sample_index],
            "corrupted": self.corrupted[corruption_index][sample_index],
            "corruption_name": str(self.corruption_specs[corruption_index]["name"]),
        }


class MixedViewTeacherDataset(Dataset[dict[str, Any]]):
    """Mirror clean-plus-corruption concatenation while retaining a clean teacher view."""

    def __init__(self, dataset: Dataset, *, corruptions: list[dict[str, Any]], seed: int) -> None:
        if not corruptions:
            raise ValueError("at least one corruption specification is required")
        self.dataset = dataset
        self.corruption_specs = [dict(spec) for spec in corruptions]
        self.corrupted = [
            SpectralCorruptionDataset(
                dataset,
                corruption=str(spec["type"]),
                severity=float(spec["severity"]),
                seed=seed,
            )
            for spec in self.corruption_specs
        ]

    def __len__(self) -> int:
        return len(self.dataset) * (1 + len(self.corrupted))

    def __getitem__(self, index: int) -> dict[str, Any]:
        block_size = len(self.dataset)
        view_index, sample_index = divmod(index, block_size)
        clean = self.dataset[sample_index]
        if view_index == 0:
            student = clean
            corruption_name = "clean"
        else:
            student = self.corrupted[view_index - 1][sample_index]
            corruption_name = str(self.corruption_specs[view_index - 1]["name"])
        return {
            "teacher": clean,
            "student": student,
            "is_corrupted": view_index > 0,
            "corruption_name": corruption_name,
        }


class GroupedSpectralDataset(Dataset[dict[str, Any]]):
    """Mirror clean-plus-corruption concatenation and expose its environment label."""

    def __init__(self, dataset: Dataset, *, corruptions: list[dict[str, Any]], seed: int) -> None:
        if not corruptions:
            raise ValueError("at least one corruption specification is required")
        self.dataset = dataset
        self.corruption_specs = [dict(spec) for spec in corruptions]
        self.group_names = ["clean", *[str(spec["name"]) for spec in self.corruption_specs]]
        if len(set(self.group_names)) != len(self.group_names):
            raise ValueError("corruption group names must be unique and cannot be named clean")
        self.corrupted = [
            SpectralCorruptionDataset(
                dataset,
                corruption=str(spec["type"]),
                severity=float(spec["severity"]),
                seed=seed,
            )
            for spec in self.corruption_specs
        ]

    def __len__(self) -> int:
        return len(self.dataset) * len(self.group_names)

    def __getitem__(self, index: int) -> dict[str, Any]:
        block_size = len(self.dataset)
        group_index, sample_index = divmod(index, block_size)
        item = dict(self.dataset[sample_index] if group_index == 0 else self.corrupted[group_index - 1][sample_index])
        item["corruption_group_index"] = torch.tensor(group_index, dtype=torch.long)
        item["corruption_group_name"] = self.group_names[group_index]
        return item


class WavelengthBridgeDataset(Dataset[dict[str, Any]]):
    """Restore a compacted spectrum to its canonical wavelength grid.

    Missing bands are linearly interpolated in raw-reflectance space when
    normalization statistics are supplied. Values outside the observed range
    use the nearest observed band. The reconstructed positions are marked
    valid so a downstream scan can carry state across the missing interval.
    """

    def __init__(
        self,
        dataset: Dataset,
        *,
        wavelength_nm: np.ndarray | torch.Tensor,
        band_mean: np.ndarray | torch.Tensor | None = None,
        band_std: np.ndarray | torch.Tensor | None = None,
    ) -> None:
        self.dataset = dataset
        self.wavelength_nm = torch.as_tensor(wavelength_nm, dtype=torch.float32).clone()
        if self.wavelength_nm.ndim != 1 or len(self.wavelength_nm) < 2:
            raise ValueError("wavelength_nm must be a one-dimensional grid with at least two bands")
        if not torch.all(self.wavelength_nm[1:] > self.wavelength_nm[:-1]):
            raise ValueError("wavelength_nm must be strictly increasing")
        if (band_mean is None) != (band_std is None):
            raise ValueError("band_mean and band_std must be provided together")
        self.band_mean = None if band_mean is None else torch.as_tensor(band_mean, dtype=torch.float32).clone()
        self.band_std = None if band_std is None else torch.as_tensor(band_std, dtype=torch.float32).clone()
        if self.band_mean is not None:
            if self.band_mean.shape != self.wavelength_nm.shape or self.band_std.shape != self.wavelength_nm.shape:
                raise ValueError("normalization statistics must match the canonical wavelength grid")
            if not torch.all(self.band_std > 0):
                raise ValueError("band_std must be positive")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = dict(self.dataset[index])
        observed_wavelength = item["wavelength_nm"].float()
        observed_x = item["x"].float()
        if observed_wavelength.ndim != 1 or observed_x.shape[0] != len(observed_wavelength):
            raise ValueError("observed spectrum and wavelengths are inconsistent")
        if len(observed_wavelength) < 2 or not torch.all(observed_wavelength[1:] > observed_wavelength[:-1]):
            raise ValueError("at least two strictly ordered observed bands are required")

        canonical = self.wavelength_nm.to(device=observed_wavelength.device)
        canonical_positions = torch.searchsorted(canonical, observed_wavelength)
        if torch.any(canonical_positions >= len(canonical)) or not torch.allclose(
            canonical.index_select(0, canonical_positions), observed_wavelength, atol=1e-3, rtol=0.0
        ):
            raise ValueError("observed wavelengths must be members of the canonical grid")

        values = observed_x
        if self.band_mean is not None:
            mean = self.band_mean.to(device=values.device, dtype=values.dtype)
            std = self.band_std.to(device=values.device, dtype=values.dtype)
            observed_mean = mean.index_select(0, canonical_positions).view(-1, 1, 1)
            observed_std = std.index_select(0, canonical_positions).view(-1, 1, 1)
            values = values * observed_std + observed_mean

        right = torch.searchsorted(observed_wavelength, canonical).clamp(max=len(observed_wavelength) - 1)
        left = (right - 1).clamp(min=0)
        left_wavelength = observed_wavelength.index_select(0, left)
        right_wavelength = observed_wavelength.index_select(0, right)
        denominator = right_wavelength - left_wavelength
        weight = torch.where(
            denominator > 0,
            (canonical - left_wavelength) / denominator.clamp_min(torch.finfo(canonical.dtype).eps),
            torch.zeros_like(canonical),
        ).clamp(0.0, 1.0).to(dtype=values.dtype)
        view_shape = (len(canonical),) + (1,) * (values.ndim - 1)
        bridged = values.index_select(0, left) + weight.view(view_shape) * (
            values.index_select(0, right) - values.index_select(0, left)
        )

        if self.band_mean is not None:
            bridged = (bridged - mean.view(-1, 1, 1)) / std.view(-1, 1, 1)

        observed_mask = torch.zeros(len(canonical), dtype=torch.bool, device=canonical.device)
        observed_mask[canonical_positions] = True
        item["x"] = bridged.to(dtype=item["x"].dtype)
        item["wavelength_nm"] = canonical.clone()
        item["band_valid_mask"] = torch.ones(len(canonical), dtype=torch.bool, device=canonical.device)
        item["band_observed_mask"] = observed_mask
        item["sample_id"] = f"{item['sample_id']}:linear_bridge"
        return item
