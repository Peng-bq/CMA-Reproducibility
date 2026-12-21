"""Conditional residual adaptation for fixed-grid missing-band observations."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


DESCRIPTOR_NAMES = (
    "missing_ratio",
    "normalized_num_missing_bands",
    "normalized_num_missing_segments",
    "normalized_longest_missing_segment",
    "normalized_largest_canonical_gap",
    "normalized_mean_observed_gap",
    "normalized_max_observed_gap",
    "normalized_largest_missing_block_width",
)


def _as_batched_wavelengths(
    wavelength_nm: torch.Tensor, batch_size: int, band_count: int
) -> torch.Tensor:
    if wavelength_nm.ndim == 1:
        wavelength_nm = wavelength_nm.unsqueeze(0).expand(batch_size, -1)
    if wavelength_nm.ndim != 2 or wavelength_nm.shape != (batch_size, band_count):
        raise ValueError(
            "wavelength_nm must have shape [bands] or [batch, bands], "
            f"got {tuple(wavelength_nm.shape)}"
        )
    if not torch.all(wavelength_nm[:, 1:] > wavelength_nm[:, :-1]):
        raise ValueError("wavelength_nm must be strictly increasing")
    return wavelength_nm


def compute_missingness_descriptor(
    band_valid_mask: torch.Tensor,
    wavelength_nm: torch.Tensor,
    *,
    include_wavelength: bool = True,
) -> torch.Tensor:
    """Return normalized compact descriptors for fixed-grid missingness.

    The first four entries describe mask topology. The final four describe
    wavelength geometry and are zeroed for the mask-only ablation.
    """
    if band_valid_mask.ndim != 2:
        raise ValueError(f"band_valid_mask must have shape [B, L], got {tuple(band_valid_mask.shape)}")
    observed = band_valid_mask.bool()
    batch_size, band_count = observed.shape
    if band_count < 2:
        raise ValueError("At least two canonical bands are required")
    if torch.any(observed.sum(dim=1) < 2):
        raise ValueError("Every sample must retain at least two observed bands")

    wavelengths = _as_batched_wavelengths(wavelength_nm, batch_size, band_count).to(
        device=observed.device, dtype=torch.float32
    )
    missing = ~observed
    missing_count = missing.sum(dim=1).to(wavelengths.dtype)
    missing_ratio = missing_count / float(band_count)
    segment_starts = missing & torch.cat(
        [torch.ones(batch_size, 1, dtype=torch.bool, device=missing.device), ~missing[:, :-1]], dim=1
    )
    segment_count = segment_starts.sum(dim=1).to(wavelengths.dtype)

    band_positions = torch.arange(
        1, band_count + 1, dtype=torch.long, device=observed.device
    ).unsqueeze(0).expand(batch_size, -1)
    last_observed_position = torch.where(observed, band_positions, 0).cummax(dim=1).values
    current_missing_run = torch.where(
        missing, band_positions - last_observed_position, 0
    )
    longest_missing = current_missing_run.max(dim=1).values.to(wavelengths.dtype) / float(band_count)

    if include_wavelength:
        epsilon = torch.finfo(wavelengths.dtype).eps
        spans = (wavelengths[:, -1] - wavelengths[:, 0]).clamp_min(epsilon)
        canonical_gaps = wavelengths[:, 1:] - wavelengths[:, :-1]
        largest_canonical_gap = canonical_gaps.max(dim=1).values / spans

        zero_indexed = band_positions - 1
        last_observed_index = torch.where(observed, zero_indexed, -1).cummax(dim=1).values
        previous_observed_index = torch.cat(
            [
                torch.full((batch_size, 1), -1, dtype=torch.long, device=observed.device),
                last_observed_index[:, :-1],
            ],
            dim=1,
        )
        valid_observed_gap = observed & (previous_observed_index >= 0)
        previous_wavelength = wavelengths.gather(1, previous_observed_index.clamp_min(0))
        observed_gaps = torch.where(
            valid_observed_gap, wavelengths - previous_wavelength, 0.0
        )
        observed_gap_count = valid_observed_gap.sum(dim=1).clamp_min(1)
        mean_observed_gap = observed_gaps.sum(dim=1) / observed_gap_count / spans
        max_observed_gap = observed_gaps.max(dim=1).values / spans

        edges = torch.empty(
            batch_size, band_count + 1, dtype=wavelengths.dtype, device=wavelengths.device
        )
        edges[:, 1:-1] = (wavelengths[:, :-1] + wavelengths[:, 1:]) * 0.5
        edges[:, 0] = wavelengths[:, 0] - canonical_gaps[:, 0] * 0.5
        edges[:, -1] = wavelengths[:, -1] + canonical_gaps[:, -1] * 0.5
        cell_widths = edges[:, 1:] - edges[:, :-1]
        cumulative_width = cell_widths.cumsum(dim=1)
        last_observed_width = torch.where(observed, cumulative_width, 0.0).cummax(dim=1).values
        current_missing_width = torch.where(
            missing, cumulative_width - last_observed_width, 0.0
        )
        full_width = (edges[:, -1] - edges[:, 0]).clamp_min(epsilon)
        largest_missing_width = current_missing_width.max(dim=1).values / full_width
        wavelength_features = torch.stack(
            [
                largest_canonical_gap,
                mean_observed_gap,
                max_observed_gap,
                largest_missing_width,
            ],
            dim=1,
        )
    else:
        wavelength_features = wavelengths.new_zeros(batch_size, 4)

    return torch.cat(
        [
            missing_ratio.unsqueeze(1),
            (missing_count / float(band_count)).unsqueeze(1),
            (segment_count / float(band_count)).unsqueeze(1),
            longest_missing.unsqueeze(1),
            wavelength_features,
        ],
        dim=1,
    )


@dataclass
class AdapterDiagnostics:
    descriptor: torch.Tensor
    gate: torch.Tensor
    raw_correction_norm: torch.Tensor
    adapter_output_norm: torch.Tensor


class ConditionalMissingnessAdapter(nn.Module):
    """Preserve a frozen clean model and adapt only explicitly missing inputs."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        feature_dim: int,
        bottleneck_dim: int = 16,
        include_wavelength: bool = True,
    ) -> None:
        super().__init__()
        if feature_dim < 1 or bottleneck_dim < 1:
            raise ValueError("feature_dim and bottleneck_dim must be positive")
        if not hasattr(backbone, "forward_features") or not hasattr(backbone, "classify_features"):
            raise TypeError("backbone must expose forward_features and classify_features")
        self.backbone = backbone
        self.feature_dim = int(feature_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.include_wavelength = bool(include_wavelength)
        descriptor_dim = len(DESCRIPTOR_NAMES)
        self.adapter = nn.Sequential(
            nn.Linear(self.feature_dim + descriptor_dim, self.bottleneck_dim),
            nn.GELU(),
            nn.Linear(self.bottleneck_dim, self.feature_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(descriptor_dim, self.bottleneck_dim),
            nn.GELU(),
            nn.Linear(self.bottleneck_dim, 1),
        )
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        self.freeze_base()

    def freeze_base(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        self.adapter.train(mode)
        self.gate.train(mode)
        return self

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def forward(
        self,
        x: torch.Tensor,
        band_valid_mask: torch.Tensor,
        wavelength_nm: torch.Tensor,
        *,
        return_diagnostics: bool = False,
    ):
        descriptor = compute_missingness_descriptor(
            band_valid_mask, wavelength_nm, include_wavelength=self.include_wavelength
        )
        features = self.backbone.forward_features(x)
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError(
                f"Backbone returned {tuple(features.shape)}; expected [B, {self.feature_dim}]"
            )
        raw_correction = self.adapter(torch.cat([features, descriptor.to(features.dtype)], dim=1))
        missing_ratio = descriptor[:, :1].to(features.dtype)
        has_missing = (missing_ratio > 0).to(features.dtype)
        gate = has_missing * missing_ratio * torch.sigmoid(self.gate(descriptor).to(features.dtype))
        contribution = gate * raw_correction
        logits = self.backbone.classify_features(features + contribution)
        if not return_diagnostics:
            return logits
        diagnostics = AdapterDiagnostics(
            descriptor=descriptor,
            gate=gate.squeeze(1),
            raw_correction_norm=raw_correction.norm(dim=1),
            adapter_output_norm=contribution.norm(dim=1),
        )
        return logits, diagnostics
