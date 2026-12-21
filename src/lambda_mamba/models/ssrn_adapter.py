"""Faithful PyTorch translation of the canonical SSRN-8 classifier.

The reference architecture is the released Keras implementation from
``zilongzhong/SSRN`` at commit
``94689c23b5400bfe61b928d9275a3fab31f90867``.  Kernel dimensions are
reordered only to follow PyTorch's ``[N, C, D, H, W]`` convention.
"""
from __future__ import annotations

import torch
from torch import nn


SSRN_REFERENCE_REPOSITORY = "https://github.com/zilongzhong/SSRN"
SSRN_REFERENCE_COMMIT = "94689c23b5400bfe61b928d9275a3fab31f90867"


class _Residual3d(nn.Module):
    """Two-convolution post-activation residual unit used by SSRN-8."""

    def __init__(self, channels: int, kernel_size: tuple[int, int, int]) -> None:
        super().__init__()
        padding = tuple(size // 2 for size in kernel_size)
        self.conv1 = nn.Conv3d(
            channels, channels, kernel_size=kernel_size, padding=padding, bias=False
        )
        self.bn1 = nn.BatchNorm3d(channels)
        self.conv2 = nn.Conv3d(
            channels, channels, kernel_size=kernel_size, padding=padding, bias=False
        )
        self.bn2 = nn.BatchNorm3d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.relu(x + residual)


class SSRN8Adapter(nn.Module):
    """SSRN-8 with an explicit pooled-feature/classifier interface.

    Local HSI tensors arrive as ``[batch, bands, height, width]``.  The
    spectral axis is mapped to Conv3D depth.  The model exposes the pooled
    24-D representation required by ``ConditionalMissingnessAdapter``.
    """

    feature_dim = 24

    def __init__(
        self,
        *,
        num_bands: int,
        num_classes: int,
        patch_size: int = 7,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        if num_bands < 19:
            raise ValueError("SSRN-8 requires at least 19 spectral bands")
        if patch_size < 7 or patch_size % 2 != 1:
            raise ValueError("patch_size must be an odd integer of at least 7")
        if num_classes < 2:
            raise ValueError("num_classes must be at least two")

        self.num_bands = int(num_bands)
        self.num_classes = int(num_classes)
        self.patch_size = int(patch_size)

        # Keras (1, 1, 7), spectral stride 2 -> PyTorch (7, 1, 1).
        self.spectral_stem = nn.Sequential(
            nn.Conv3d(1, 24, kernel_size=(7, 1, 1), stride=(2, 1, 1), bias=False),
            nn.BatchNorm3d(24),
            nn.ReLU(inplace=True),
        )
        self.spectral_residual = _Residual3d(24, (7, 1, 1))
        spectral_length = (self.num_bands - 7) // 2 + 1
        self.spectral_collapse = nn.Sequential(
            nn.Conv3d(
                24, 128, kernel_size=(spectral_length, 1, 1), bias=False
            ),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
        )

        # The released reshape treats 128 collapsed spectral features as the
        # depth of a single-channel volume before the spatial 3-D convolution.
        self.spatial_stem = nn.Sequential(
            nn.Conv3d(1, 24, kernel_size=(128, 3, 3), bias=False),
            nn.BatchNorm3d(24),
            nn.ReLU(inplace=True),
        )
        self.spatial_residual = _Residual3d(24, (1, 3, 3))
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(float(dropout))
        self.classifier = nn.Linear(self.feature_dim, self.num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [B, bands, H, W], got {tuple(x.shape)}")
        if x.shape[1] != self.num_bands:
            raise ValueError(f"Expected {self.num_bands} bands, got {x.shape[1]}")
        if tuple(x.shape[-2:]) != (self.patch_size, self.patch_size):
            raise ValueError(
                f"Expected {self.patch_size}x{self.patch_size} patches, "
                f"got {tuple(x.shape[-2:])}"
            )

        x = x.unsqueeze(1)  # [B, 1, spectral, H, W]
        x = self.spectral_stem(x)
        x = self.spectral_residual(x)
        x = self.spectral_collapse(x)  # [B, 128, 1, H, W]
        if x.shape[1:3] != (128, 1):
            raise RuntimeError(f"Unexpected collapsed spectral shape: {tuple(x.shape)}")
        x = x.squeeze(2).unsqueeze(1)  # [B, 1, 128, H, W]
        x = self.spatial_stem(x)
        x = self.spatial_residual(x)
        features = self.pool(x).flatten(1)
        if features.shape[1] != self.feature_dim:
            raise RuntimeError(f"Unexpected SSRN feature shape: {tuple(features.shape)}")
        return features

    def classify_features(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError(
                f"Expected pooled features [B, {self.feature_dim}], got {tuple(features.shape)}"
            )
        return self.classifier(self.dropout(features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classify_features(self.forward_features(x))
