"""Mechanism ablations for the Mask-only CMA protection gate.

The compensation network and descriptor are identical across variants.  Only
the scalar multiplier applied to the predicted feature correction changes:

``ungated``
    ``g = 1``
``binary``
    ``g = 1[q > 0]``
``q_only``
    ``g = q`` (``q`` is exactly zero for a complete spectrum)
``cma``
    ``g = 1[q > 0] q sigmoid(a_phi(d_m))``

All variants instantiate the same modules so checkpoints have the same schema
and nominal parameter budget.  The gate MLP is intentionally inactive for the
first three variants; their effective optimized parameter count is therefore
the residual-compensation MLP count rather than the nominal module count.
"""
from __future__ import annotations

import torch

from .conditional_missingness_adapter import (
    AdapterDiagnostics,
    ConditionalMissingnessAdapter,
    compute_missingness_descriptor,
)


GATE_VARIANTS = ("ungated", "binary", "q_only", "cma")


class GateDecompositionAdapter(ConditionalMissingnessAdapter):
    """Conditional adapter with a frozen, explicitly named gate rule."""

    def __init__(self, *args, gate_variant: str, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if gate_variant not in GATE_VARIANTS:
            raise ValueError(
                f"gate_variant must be one of {GATE_VARIANTS}, got {gate_variant!r}"
            )
        self.gate_variant = gate_variant

    def effective_trainable_parameter_count(self) -> int:
        """Return parameters that can receive gradients under this gate rule."""
        if self.gate_variant == "cma":
            return self.trainable_parameter_count()
        return sum(parameter.numel() for parameter in self.adapter.parameters())

    def forward(
        self,
        x: torch.Tensor,
        band_valid_mask: torch.Tensor,
        wavelength_nm: torch.Tensor,
        *,
        return_diagnostics: bool = False,
    ):
        descriptor = compute_missingness_descriptor(
            band_valid_mask,
            wavelength_nm,
            include_wavelength=self.include_wavelength,
        )
        features = self.backbone.forward_features(x)
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError(
                f"Backbone returned {tuple(features.shape)}; expected [B, {self.feature_dim}]"
            )
        raw_correction = self.adapter(
            torch.cat([features, descriptor.to(features.dtype)], dim=1)
        )
        q = descriptor[:, :1].to(features.dtype)
        if self.gate_variant == "ungated":
            gate = torch.ones_like(q)
        elif self.gate_variant == "binary":
            gate = (q > 0).to(features.dtype)
        elif self.gate_variant == "q_only":
            gate = q
        else:
            gate = (q > 0).to(features.dtype) * q * torch.sigmoid(
                self.gate(descriptor).to(features.dtype)
            )
        contribution = gate * raw_correction
        logits = self.backbone.classify_features(features + contribution)
        if not return_diagnostics:
            return logits
        return logits, AdapterDiagnostics(
            descriptor=descriptor,
            gate=gate.squeeze(1),
            raw_correction_norm=raw_correction.norm(dim=1),
            adapter_output_norm=contribution.norm(dim=1),
        )
