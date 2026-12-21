from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def compute_scan_gaps(
    wavelength_nm: torch.Tensor,
    valid_mask: torch.Tensor,
    lambda_scale_nm: float,
) -> torch.Tensor:
    """Compute normalized gaps on the already compacted scan sequence."""
    if wavelength_nm.shape != valid_mask.shape or wavelength_nm.ndim != 2:
        raise ValueError("wavelength_nm and valid_mask must both have shape [B, L]")
    if lambda_scale_nm <= 0:
        raise ValueError("lambda_scale_nm must be positive")
    gaps = torch.zeros_like(wavelength_nm, dtype=torch.float32)
    for batch_index in range(wavelength_nm.shape[0]):
        length = int(valid_mask[batch_index].sum())
        if length < 2:
            raise ValueError("At least two valid bands are required")
        values = wavelength_nm[batch_index, :length].float()
        differences = torch.abs(values[1:] - values[:-1]) / float(lambda_scale_nm)
        reference_gap = torch.quantile(differences, 0.5)
        gaps[batch_index, 0] = reference_gap
        gaps[batch_index, 1:length] = differences
    return gaps


def transform_scan_gaps(
    gaps: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    mode: str,
    permutation_seed: int = 0,
) -> torch.Tensor:
    """Build causal controls for the physical-gap sanity ablation."""
    if gaps.shape != valid_mask.shape or gaps.ndim != 2:
        raise ValueError("gaps and valid_mask must both have shape [B, L]")
    if mode == "physical":
        return gaps
    if mode == "unit":
        return valid_mask.to(dtype=gaps.dtype)
    if mode != "permuted":
        raise ValueError(f"Unknown gap mode: {mode}")

    result = torch.zeros_like(gaps)
    for batch_index in range(gaps.shape[0]):
        length = int(valid_mask[batch_index].sum())
        if length < 2:
            raise ValueError("At least two valid bands are required")
        result[batch_index, 0] = gaps[batch_index, 0]
        internal = gaps[batch_index, 1:length]
        # The value-dependent signature makes the wrong-alignment control
        # deterministic for a given corrupted wavelength sequence.
        weights = torch.arange(1, length, dtype=torch.int64)
        quantized = torch.round(internal.detach().cpu() * 1_000).to(torch.int64)
        signature = int((quantized * weights).sum().item())
        generator = torch.Generator(device="cpu")
        generator.manual_seed((int(permutation_seed) + signature + 104729 * length) % (2**63 - 1))
        permutation = torch.randperm(length - 1, generator=generator).to(gaps.device)
        result[batch_index, 1:length] = internal.index_select(0, permutation)
    return result


def boundary_reset_factor(
    gap: torch.Tensor,
    *,
    mode: str,
    threshold: float,
    strength: float,
) -> torch.Tensor:
    """Return the state-retention factor at a spectral boundary."""
    if threshold <= 0 or strength < 0:
        raise ValueError("threshold must be positive and strength non-negative")
    if mode == "none":
        return torch.ones_like(gap, dtype=torch.float32)
    excess = (gap.float() - float(threshold)).clamp_min(0.0)
    if mode == "hard":
        return (excess <= 0).to(dtype=torch.float32)
    if mode == "soft":
        return torch.exp(-float(strength) * excess)
    raise ValueError(f"Unknown boundary reset mode: {mode}")


def reverse_valid_sequence(tensor: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    result = torch.zeros_like(tensor)
    for batch_index in range(tensor.shape[0]):
        length = int(valid_mask[batch_index].sum())
        result[batch_index, :length] = tensor[batch_index, :length].flip(0)
    return result


class ContinuousCoordinateEncoding(nn.Module):
    def __init__(self, d_model: int, num_frequencies: int = 6) -> None:
        super().__init__()
        frequencies = 2.0 ** torch.arange(num_frequencies, dtype=torch.float32)
        self.register_buffer("frequencies", frequencies, persistent=False)
        feature_dim = 1 + 2 * num_frequencies
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, coordinate: torch.Tensor) -> torch.Tensor:
        angles = 2.0 * math.pi * coordinate.unsqueeze(-1) * self.frequencies
        features = torch.cat([coordinate.unsqueeze(-1), angles.sin(), angles.cos()], dim=-1)
        return self.projection(features)


class PhysicalBandTokenizer(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(1, d_model, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, bands, height, width = x.shape
        tokens = self.spatial(x.reshape(batch_size * bands, 1, height, width))
        return tokens.reshape(batch_size, bands, -1)


class ReferenceSelectiveScan(nn.Module):
    """Readable PyTorch selective scan used to validate the physical-delta math."""

    def __init__(
        self,
        d_model: int,
        d_state: int,
        delta_min: float,
        delta_max: float,
        *,
        boundary_mode: str = "none",
        boundary_threshold: float = 1.5,
        boundary_strength: float = 1.0,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(d_model, 2 * d_model)
        self.delta_projection = nn.Linear(d_model, d_model)
        self.bc_projection = nn.Linear(d_model, 2 * d_state)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(d_model, 1))
        self.D = nn.Parameter(torch.ones(d_model))
        self.delta_bias = nn.Parameter(torch.full((d_model,), -3.0))
        self.output_projection = nn.Linear(d_model, d_model)
        self.delta_min = delta_min
        self.delta_max = delta_max
        if boundary_mode not in {"none", "hard", "soft"}:
            raise ValueError(f"Unknown boundary reset mode: {boundary_mode}")
        self.boundary_mode = boundary_mode
        self.boundary_threshold = boundary_threshold
        self.boundary_strength = boundary_strength

    def forward(
        self,
        tokens: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        physical_gap: torch.Tensor | None,
    ) -> torch.Tensor:
        batch_size, length, d_model = tokens.shape
        u, gate = self.input_projection(tokens).chunk(2, dim=-1)
        u = F.silu(u)
        gate = torch.sigmoid(gate)
        delta = F.softplus(self.delta_projection(tokens).float() + self.delta_bias)
        if physical_gap is not None and self.boundary_mode == "none":
            delta = delta * physical_gap.float().unsqueeze(-1)
        delta = delta.clamp(self.delta_min, self.delta_max)
        delta = torch.where(valid_mask.unsqueeze(-1), delta, torch.zeros_like(delta))

        bc = self.bc_projection(tokens.float())
        input_B, output_C = bc.chunk(2, dim=-1)
        A = -torch.exp(self.A_log.float())
        state = torch.zeros(batch_size, d_model, A.shape[1], device=tokens.device, dtype=torch.float32)
        outputs: list[torch.Tensor] = []
        for step in range(length):
            step_valid = valid_mask[:, step].view(batch_size, 1, 1)
            step_delta = delta[:, step].unsqueeze(-1)
            if physical_gap is not None and self.boundary_mode != "none":
                retention = boundary_reset_factor(
                    physical_gap[:, step],
                    mode=self.boundary_mode,
                    threshold=self.boundary_threshold,
                    strength=self.boundary_strength,
                ).view(batch_size, 1, 1)
                state = state * retention
            transition = torch.exp(step_delta * A.unsqueeze(0))
            input_contribution = (
                step_delta
                * input_B[:, step].unsqueeze(1)
                * u[:, step].float().unsqueeze(-1)
            )
            updated = transition * state + input_contribution
            state = torch.where(step_valid, updated, state)
            output = (state * output_C[:, step].unsqueeze(1)).sum(dim=-1)
            output = (output + self.D.float() * u[:, step].float()) * gate[:, step].float()
            output = torch.where(valid_mask[:, step].unsqueeze(-1), output, torch.zeros_like(output))
            outputs.append(output)
        return self.output_projection(torch.stack(outputs, dim=1).to(tokens.dtype))


class LambdaSpectralClassifier(nn.Module):
    VARIANTS = {"k0_index", "k1_wavelength", "k2_lambda", "k3_boundary_hard", "k4_boundary_soft"}
    POOLING_MODES = {"mean", "attention", "missing_aware", "bounded_missing_aware"}
    POOLING_METADATA_MODES = {"physical", "permuted", "zero"}
    POOLING_METADATA_DIM = 4
    POOLING_CORRECTION_REFERENCE_FRACTION = 0.30
    POOLING_CORRECTION_MAX_LOGIT = 0.50

    def __init__(
        self,
        *,
        num_classes: int,
        variant: str,
        wavelength_min_nm: float,
        wavelength_max_nm: float,
        lambda_scale_nm: float,
        d_model: int = 24,
        d_state: int = 4,
        delta_min: float = 1e-4,
        delta_max: float = 1.0,
        pooling_mode: str = "mean",
        pooling_hidden_multiplier: int = 1,
        num_nominal_bands: int | None = None,
    ) -> None:
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")
        if pooling_mode not in self.POOLING_MODES:
            raise ValueError(f"Unknown pooling mode: {pooling_mode}")
        if pooling_hidden_multiplier < 1:
            raise ValueError("pooling_hidden_multiplier must be positive")
        self.variant = variant
        self.pooling_mode = pooling_mode
        self.wavelength_min_nm = wavelength_min_nm
        self.wavelength_max_nm = wavelength_max_nm
        self.lambda_scale_nm = lambda_scale_nm
        self.num_nominal_bands = int(num_nominal_bands or round(
            (wavelength_max_nm - wavelength_min_nm) / lambda_scale_nm
        ) + 1)
        if self.num_nominal_bands < 2:
            raise ValueError("num_nominal_bands must be at least two")
        self.tokenizer = PhysicalBandTokenizer(d_model)
        self.coordinate_encoding = ContinuousCoordinateEncoding(d_model)
        boundary_mode = {
            "k3_boundary_hard": "hard",
            "k4_boundary_soft": "soft",
        }.get(variant, "none")
        self.scan = ReferenceSelectiveScan(
            d_model,
            d_state,
            delta_min,
            delta_max,
            boundary_mode=boundary_mode,
        )
        self.norm = nn.LayerNorm(d_model)
        # Initialize the shared classifier before any optional pooling module
        # so paired regimes keep identical shared-parameter initialization.
        self.classifier = nn.Linear(d_model, num_classes)
        self.pooler: nn.Module | None = None
        self.metadata_pooler: nn.Module | None = None
        self.pooling_correction_strength: nn.Parameter | None = None
        if pooling_mode in {"attention", "missing_aware"}:
            metadata_dim = self.POOLING_METADATA_DIM
            # The two scorers have exactly the same parameter count.  For the
            # default d_model=32 this gives 19 hidden units for content-only
            # attention and 17 for the joint content/metadata scorer.
            divisor = math.gcd(d_model + 2, d_model + metadata_dim + 2)
            if pooling_mode == "attention":
                hidden = (d_model + metadata_dim + 2) // divisor
                input_dim = d_model
            else:
                hidden = (d_model + 2) // divisor
                input_dim = d_model + metadata_dim
            hidden *= int(pooling_hidden_multiplier)
            self.pooler = nn.Sequential(
                nn.Linear(input_dim, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 1),
            )
        elif pooling_mode == "bounded_missing_aware":
            # Keep the content scorer identical to the ordinary attention
            # scorer.  A separate small metadata branch can only add a
            # bounded correction, and starts with exactly zero influence.
            metadata_dim = self.POOLING_METADATA_DIM
            divisor = math.gcd(d_model + 2, d_model + metadata_dim + 2)
            content_hidden = ((d_model + metadata_dim + 2) // divisor) * int(
                pooling_hidden_multiplier
            )
            metadata_hidden = 11 * int(pooling_hidden_multiplier)
            self.pooler = nn.Sequential(
                nn.Linear(d_model, content_hidden),
                nn.SiLU(),
                nn.Linear(content_hidden, 1),
            )
            self.metadata_pooler = nn.Sequential(
                nn.Linear(metadata_dim, metadata_hidden),
                nn.SiLU(),
                nn.Linear(metadata_hidden, 1),
            )
            self.pooling_correction_strength = nn.Parameter(torch.zeros(()))

    def _pooling_metadata(
        self,
        wavelength_nm: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        mode: str,
        permutation_seed: int,
    ) -> torch.Tensor:
        if mode not in self.POOLING_METADATA_MODES:
            raise ValueError(f"Unknown pooling metadata mode: {mode}")
        metadata = torch.zeros(
            *wavelength_nm.shape,
            self.POOLING_METADATA_DIM,
            device=wavelength_nm.device,
            dtype=torch.float32,
        )
        if mode == "zero":
            return metadata
        for batch_index in range(wavelength_nm.shape[0]):
            length = int(valid_mask[batch_index].sum())
            if length < 2:
                raise ValueError("At least two valid bands are required")
            values = wavelength_nm[batch_index, :length].float()
            left_excess = torch.zeros(length, device=values.device, dtype=torch.float32)
            right_excess = torch.zeros_like(left_excess)
            left_excess[0] = (values[0] - float(self.wavelength_min_nm)) / float(self.lambda_scale_nm)
            right_excess[-1] = (float(self.wavelength_max_nm) - values[-1]) / float(self.lambda_scale_nm)
            internal = (values[1:] - values[:-1]).abs() / float(self.lambda_scale_nm) - 1.0
            left_excess[1:] = internal
            right_excess[:-1] = internal
            retained_ratio = float(length) / float(self.num_nominal_bands)
            metadata[batch_index, :length] = torch.stack(
                [
                    torch.log1p(left_excess.clamp_min(0.0)),
                    torch.log1p(right_excess.clamp_min(0.0)),
                    torch.log1p((left_excess - right_excess).abs()),
                    torch.full_like(left_excess, retained_ratio),
                ],
                dim=-1,
            )
            if mode == "permuted":
                generator = torch.Generator(device="cpu")
                signature = int(torch.round(values.detach().cpu() * 10).sum().item())
                generator.manual_seed(
                    (int(permutation_seed) + signature + 104729 * length) % (2**63 - 1)
                )
                permutation = torch.randperm(length, generator=generator).to(values.device)
                metadata[batch_index, :length] = metadata[batch_index, :length].index_select(
                    0, permutation
                )
        return metadata

    def _bounded_pooling_correction(
        self,
        metadata: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.metadata_pooler is None or self.pooling_correction_strength is None:
            raise RuntimeError("Bounded metadata correction was not initialized")
        if metadata.shape[:2] != valid_mask.shape:
            raise ValueError("metadata and valid_mask batch/sequence dimensions must match")
        retained_fraction = valid_mask.sum(dim=1).float() / float(self.num_nominal_bands)
        missing_fraction = (1.0 - retained_fraction).clamp(0.0, 1.0)
        missing_gate = (
            missing_fraction / float(self.POOLING_CORRECTION_REFERENCE_FRACTION)
        ).clamp(0.0, 1.0)
        metadata_score = self.metadata_pooler(metadata).squeeze(-1).float()
        return (
            float(self.POOLING_CORRECTION_MAX_LOGIT)
            * torch.tanh(self.pooling_correction_strength.float())
            * missing_gate.unsqueeze(1)
            * torch.tanh(metadata_score)
        )

    def _pool(
        self,
        encoded: torch.Tensor,
        wavelength_nm: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        metadata_mode: str,
        metadata_permutation_seed: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self.pooling_mode == "mean":
            weights = valid_mask.float() / valid_mask.sum(dim=1, keepdim=True).clamp_min(1)
            return (encoded * weights.unsqueeze(-1)).sum(dim=1), weights, None
        if self.pooler is None:
            raise RuntimeError("Attention pooler was not initialized")
        metadata = None
        scorer_input = encoded
        if self.pooling_mode == "missing_aware":
            metadata = self._pooling_metadata(
                wavelength_nm,
                valid_mask,
                mode=metadata_mode,
                permutation_seed=metadata_permutation_seed,
            )
            scorer_input = torch.cat([encoded, metadata.to(encoded.dtype)], dim=-1)
        scores = self.pooler(scorer_input).squeeze(-1).float()
        if self.pooling_mode == "bounded_missing_aware":
            metadata = self._pooling_metadata(
                wavelength_nm,
                valid_mask,
                mode=metadata_mode,
                permutation_seed=metadata_permutation_seed,
            )
            correction = (
                torch.zeros_like(scores)
                if metadata_mode == "zero"
                else self._bounded_pooling_correction(
                    metadata.to(encoded.dtype),
                    valid_mask,
                )
            )
            scores = scores + correction
        scores = scores.masked_fill(~valid_mask.bool(), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1) * valid_mask.float()
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(torch.finfo(weights.dtype).eps)
        pooled = (encoded * weights.to(encoded.dtype).unsqueeze(-1)).sum(dim=1)
        return pooled, weights, metadata

    def _coordinate(self, wavelength_nm: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        if self.variant == "k0_index":
            coordinate = torch.zeros_like(wavelength_nm)
            for batch_index in range(wavelength_nm.shape[0]):
                length = int(valid_mask[batch_index].sum())
                coordinate[batch_index, :length] = torch.linspace(
                    0.0, 1.0, length, device=wavelength_nm.device, dtype=wavelength_nm.dtype
                )
            return coordinate
        span = self.wavelength_max_nm - self.wavelength_min_nm
        return (wavelength_nm - self.wavelength_min_nm) / span

    def forward_features(
        self,
        x: torch.Tensor,
        wavelength_nm: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        gap_mode: str = "physical",
        gap_permutation_seed: int = 0,
        pooling_metadata_mode: str = "physical",
        pooling_metadata_permutation_seed: int = 0,
    ) -> dict[str, torch.Tensor]:
        if gap_mode not in {"physical", "unit", "permuted"}:
            raise ValueError(f"Unknown gap mode: {gap_mode}")
        tokens = self.tokenizer(x)
        coordinate = self._coordinate(wavelength_nm, valid_mask)
        tokens = (tokens + self.coordinate_encoding(coordinate)) * valid_mask.unsqueeze(-1)

        gap = None
        if self.variant in {"k2_lambda", "k3_boundary_hard", "k4_boundary_soft"}:
            gap = compute_scan_gaps(wavelength_nm, valid_mask, self.lambda_scale_nm)
            if self.variant == "k2_lambda":
                gap = transform_scan_gaps(
                    gap,
                    valid_mask,
                    mode=gap_mode,
                    permutation_seed=gap_permutation_seed,
                )
        forward = self.scan(tokens, valid_mask, physical_gap=gap)

        reverse_tokens = reverse_valid_sequence(tokens, valid_mask)
        reverse_wavelength = reverse_valid_sequence(wavelength_nm, valid_mask)
        reverse_gap = None
        if self.variant in {"k2_lambda", "k3_boundary_hard", "k4_boundary_soft"}:
            reverse_gap = compute_scan_gaps(reverse_wavelength, valid_mask, self.lambda_scale_nm)
            if self.variant == "k2_lambda":
                reverse_gap = transform_scan_gaps(
                    reverse_gap,
                    valid_mask,
                    mode=gap_mode,
                    permutation_seed=gap_permutation_seed + 1,
                )
        backward = self.scan(reverse_tokens, valid_mask, physical_gap=reverse_gap)
        backward = reverse_valid_sequence(backward, valid_mask)

        encoded = self.norm(0.5 * (forward + backward))
        pooled, pooling_weights, pooling_metadata = self._pool(
            encoded,
            wavelength_nm,
            valid_mask,
            metadata_mode=pooling_metadata_mode,
            metadata_permutation_seed=pooling_metadata_permutation_seed,
        )
        return {
            "logits": self.classifier(pooled),
            "encoded": encoded,
            "pooled": pooled,
            "pooling_weights": pooling_weights,
            "pooling_metadata": pooling_metadata,
        }

    def forward(
        self,
        x: torch.Tensor,
        wavelength_nm: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        gap_mode: str = "physical",
        gap_permutation_seed: int = 0,
        pooling_metadata_mode: str = "physical",
        pooling_metadata_permutation_seed: int = 0,
    ) -> torch.Tensor:
        return self.forward_features(
            x,
            wavelength_nm,
            valid_mask,
            gap_mode=gap_mode,
            gap_permutation_seed=gap_permutation_seed,
            pooling_metadata_mode=pooling_metadata_mode,
            pooling_metadata_permutation_seed=pooling_metadata_permutation_seed,
        )["logits"]
