"""Inference-only binary bypass around an unchanged, already-trained B1."""
import torch
from torch import nn


class PostHocBinaryBypass(nn.Module):
    def __init__(self, b1):
        super().__init__()
        if getattr(b1, 'method', None) != 'B1':
            raise ValueError('B5 requires the ordinary B1 implementation/checkpoint')
        self.b1 = b1
        self.eval()

    def train(self, mode=False):
        if mode:
            raise RuntimeError('B5 is an inference-only wrapper; training is disabled')
        super().train(False)
        return self

    def forward(self, x, mask, wavelength):
        complete = mask.all(dim=1)
        if bool(complete.all()):
            # No descriptor, residual adapter or adapted classification is run.
            return self.b1.backbone(x)
        if not bool(complete.any()):
            # Literal existing B1 forward, with identical batch and parameters.
            return self.b1(x, mask, wavelength)
        # Mixed batch: preserve the original full-batch frozen feature path and
        # invoke B1's residual subpath only for missing rows. Different adapter
        # batch shape may introduce floating point differences vs full B1.
        features = self.b1.backbone.forward_features(x)
        base = self.b1.backbone.classify_features(features)
        idx = (~complete).nonzero(as_tuple=False).flatten()
        d3 = self.b1.descriptor(mask[idx], wavelength[idx]).to(features.dtype)
        result = base.clone()
        result[idx] = self.b1.from_features(features[idx], d3, base[idx])
        return result
