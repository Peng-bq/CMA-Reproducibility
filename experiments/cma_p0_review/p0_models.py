"""Additive P0 mechanism controls; no original module is modified."""
import torch
from torch import nn
from lambda_mamba.models.conditional_missingness_adapter import compute_missingness_descriptor


class MechanismAdapter(nn.Module):
    def __init__(self, backbone, method):
        super().__init__()
        if method not in ('F0', 'B1', 'B2', 'B3', 'B4'):
            raise ValueError(method)
        self.backbone = backbone
        self.method = method
        if method != 'F0':
            self.adapter = nn.Sequential(nn.Linear(67, 16), nn.GELU(), nn.Linear(16, 64))
            nn.init.zeros_(self.adapter[-1].weight)
            nn.init.zeros_(self.adapter[-1].bias)
        if method == 'B2':
            self.gate = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1))
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    @staticmethod
    def descriptor(mask, wavelength):
        return compute_missingness_descriptor(mask, wavelength, include_wavelength=False)[:, [0, 2, 3]]

    def from_features(self, features, d3, base=None):
        if base is None:
            base = self.backbone.classify_features(features)
        if self.method == 'F0':
            return base
        if self.method == 'B4':
            missing = d3[:, 0] > 0
            if not missing.any():
                return base
            idx = missing.nonzero(as_tuple=False).flatten()
            correction = self.adapter(torch.cat([features[idx], d3[idx]], 1))
            result = base.clone()
            result[idx] = self.backbone.classify_features(features[idx] + correction)
            return result
        correction = self.adapter(torch.cat([features, d3], 1))
        if self.method == 'B2':
            correction = torch.sigmoid(self.gate(d3)) * correction
        return self.backbone.classify_features(features + correction)

    def forward(self, x, mask, wavelength):
        # Entirely complete batches call the original frozen model directly.
        # Descriptor, adapter and gate are never evaluated on this path.
        if self.method == 'F0' or (self.method == 'B4' and bool(mask.all())):
            return self.backbone(x)
        z = self.backbone.forward_features(x)
        base = self.backbone.classify_features(z)
        return self.from_features(z, self.descriptor(mask, wavelength).to(z.dtype), base)

    def trainable_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
