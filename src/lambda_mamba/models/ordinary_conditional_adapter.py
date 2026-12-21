"""Non-preserving conditional-adapter control for the hard-gate ablation.

This module is deliberately separate from the frozen CMA implementation.  It
keeps the same descriptor, residual adapter, gate MLP and parameter budget,
but removes only CMA's hard zero-preservation multiplier.  It is therefore a
mechanism control, not a replacement for the final CMA model.
"""
from __future__ import annotations

import torch

from .conditional_missingness_adapter import (
    AdapterDiagnostics,
    ConditionalMissingnessAdapter,
    compute_missingness_descriptor,
)


class OrdinaryConditionalAdapter(ConditionalMissingnessAdapter):
    """Conditional residual adapter without structural clean preservation.

    CMA uses ``has_missing * missing_ratio * sigmoid(.)``.  This control uses
    only ``sigmoid(.)`` so a clean input is not structurally forced to leave
    the frozen classifier unchanged after adaptation.
    """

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
        gate = torch.sigmoid(self.gate(descriptor).to(features.dtype))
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
