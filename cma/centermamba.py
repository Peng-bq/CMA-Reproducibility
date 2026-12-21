"""Verbatim final class isolated from experiment-runner imports. See SOURCE_FILE_MAPPING.csv."""
from __future__ import annotations
import torch
from torch import nn
from lambda_mamba.models.conditional_missingness_adapter import AdapterDiagnostics, compute_missingness_descriptor
VARIANTS = ("d8", "d3")


class BinaryDescriptorAdapter(nn.Module):
    def __init__(self, backbone: nn.Module, descriptor_mode: str, feature_dim=64, bottleneck_dim=16):
        super().__init__()
        if descriptor_mode not in VARIANTS:
            raise ValueError(descriptor_mode)
        self.backbone = backbone
        self.descriptor_mode = descriptor_mode
        self.feature_dim = feature_dim
        self.bottleneck_dim = bottleneck_dim
        self.descriptor_dim = 8 if descriptor_mode == "d8" else 3
        self.adapter = nn.Sequential(
            nn.Linear(feature_dim + self.descriptor_dim, bottleneck_dim), nn.GELU(), nn.Linear(bottleneck_dim, feature_dim)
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
        if self.descriptor_mode == "d8":
            return raw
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
        return logits, AdapterDiagnostics(d, gate.squeeze(1), raw.norm(dim=1), contribution.norm(dim=1))
