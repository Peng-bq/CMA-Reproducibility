"""Verbatim final class isolated from experiment-runner imports. See SOURCE_FILE_MAPPING.csv."""
from __future__ import annotations
import torch
from torch import nn
from lambda_mamba.models.conditional_missingness_adapter import AdapterDiagnostics, compute_missingness_descriptor


class FinalD3BinaryAdapter(nn.Module):
    """Frozen-backbone residual adapter with D3 and g=I[q>0]."""

    def __init__(self, backbone: nn.Module, feature_dim: int, bottleneck_dim: int = 16):
        super().__init__()
        self.backbone = backbone
        self.feature_dim = int(feature_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.descriptor_dim = 3
        self.adapter = nn.Sequential(
            nn.Linear(self.feature_dim + 3, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, self.feature_dim),
        )
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        self.freeze_base()

    def freeze_base(self):
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        self.adapter.train(mode)
        return self

    def descriptor(self, mask, wavelength):
        raw = compute_missingness_descriptor(mask, wavelength, include_wavelength=False)
        return raw[:, [0, 2, 3]]

    def trainable_parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x, mask, wavelength, return_diagnostics=False):
        d = self.descriptor(mask, wavelength)
        z = self.backbone.forward_features(x)
        raw = self.adapter(torch.cat([z, d.to(z.dtype)], dim=1))
        q = d[:, :1].to(z.dtype)
        gate = (q > 0).to(z.dtype)
        contribution = gate * raw
        logits = self.backbone.classify_features(z + contribution)
        if not return_diagnostics:
            return logits
        return logits, AdapterDiagnostics(
            descriptor=d,
            gate=gate.squeeze(1),
            raw_correction_norm=raw.norm(dim=1),
            adapter_output_norm=contribution.norm(dim=1),
        )
