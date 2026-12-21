"""Non-invasive interface wrapper for the released SpectralFormer source.

The official implementation remains unmodified under ``third_party``.  This
module exposes the final CLS representation and the original classifier as the
two small interface methods required by ConditionalMissingnessAdapter.
"""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import importlib.util
import sys
from pathlib import Path

import torch
from torch import nn


_OFFICIAL_MODULE_NAME = "_lambda_mamba_official_spectralformer"


def official_spectralformer_root() -> Path:
    """Return the unmodified, separately tracked official source directory."""
    return external_root("CMA_SPECTRALFORMER_ROOT", "third_party/IEEE_TGRS_SpectralFormer-main")


def load_official_spectralformer_class():
    """Load the released ``ViT`` class without copying or editing its source."""
    source_file = official_spectralformer_root() / "vit_pytorch.py"
    if not source_file.is_file():
        raise FileNotFoundError(
            "Missing released SpectralFormer source at "
            f"{source_file}. Restore the audited third-party archive before use."
        )
    module = sys.modules.get(_OFFICIAL_MODULE_NAME)
    if module is None:
        spec = importlib.util.spec_from_file_location(_OFFICIAL_MODULE_NAME, source_file)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot create an import specification for {source_file}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[_OFFICIAL_MODULE_NAME] = module
        spec.loader.exec_module(module)
    model_class = getattr(module, "ViT", None)
    if model_class is None:
        raise ImportError(f"Released source does not expose ViT: {source_file}")
    return model_class


class SpectralFormerAdapter(nn.Module):
    """Expose the released SpectralFormer CLS representation and classifier.

    Inputs follow the local HSI protocol, ``[batch, bands, height, width]``.
    They are transformed to the released model's group-wise spectral layout,
    ``[batch, bands, patch_size**2 * near_band]``.  The group ordering exactly
    matches ``gain_neighborhood_band`` in the released ``demo.py``.
    """

    def __init__(
        self,
        *,
        num_bands: int,
        patch_size: int,
        num_classes: int,
        near_band: int = 3,
        dim: int = 64,
        depth: int = 5,
        heads: int = 4,
        mlp_dim: int = 8,
        dropout: float = 0.1,
        emb_dropout: float = 0.1,
        mode: str = "CAF",
    ) -> None:
        super().__init__()
        if num_bands < 2:
            raise ValueError("num_bands must be at least two")
        if patch_size < 1 or patch_size % 2 != 1:
            raise ValueError("patch_size must be a positive odd integer")
        if near_band < 1 or near_band % 2 != 1:
            raise ValueError("near_band must be a positive odd integer")
        if num_classes < 2:
            raise ValueError("num_classes must be at least two")
        if mode not in {"ViT", "CAF"}:
            raise ValueError("mode must be either 'ViT' or 'CAF'")

        self.num_bands = int(num_bands)
        self.patch_size = int(patch_size)
        self.near_band = int(near_band)
        self.feature_dim = int(dim)
        self.num_classes = int(num_classes)
        self.mode = mode

        model_class = load_official_spectralformer_class()
        self.model = model_class(
            image_size=self.patch_size,
            near_band=self.near_band,
            num_patches=self.num_bands,
            num_classes=self.num_classes,
            dim=self.feature_dim,
            depth=int(depth),
            heads=int(heads),
            mlp_dim=int(mlp_dim),
            dropout=float(dropout),
            emb_dropout=float(emb_dropout),
            mode=self.mode,
        )

    def grouped_band_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Reproduce the released cyclic group-wise-band preprocessing exactly."""
        if x.ndim != 4:
            raise ValueError(f"Expected input [B, C, H, W], got {tuple(x.shape)}")
        batch_size, bands, height, width = x.shape
        if bands != self.num_bands:
            raise ValueError(f"Expected {self.num_bands} bands, got {bands}")
        if (height, width) != (self.patch_size, self.patch_size):
            raise ValueError(
                f"Expected {self.patch_size}x{self.patch_size} patches, got {height}x{width}"
            )

        spatial_positions = self.patch_size * self.patch_size
        flattened = x.reshape(batch_size, bands, spatial_positions)
        half_window = self.near_band // 2
        groups: list[torch.Tensor] = []
        # The released code orders left neighbours +1, +2, ..., then center,
        # then right neighbours -1, -2, ... along the concatenated feature axis.
        for offset in range(1, half_window + 1):
            groups.append(torch.roll(flattened, shifts=offset, dims=1))
        groups.append(flattened)
        for offset in range(1, half_window + 1):
            groups.append(torch.roll(flattened, shifts=-offset, dims=1))
        return torch.cat(groups, dim=2)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the released model's final CLS representation before ``mlp_head``."""
        grouped = self.grouped_band_tokens(x)
        tokens = self.model.patch_to_embedding(grouped)
        batch_size, token_count, _ = tokens.shape
        expected_token_count = self.num_bands
        if token_count != expected_token_count:
            raise RuntimeError(
                f"Released token count changed: expected {expected_token_count}, got {token_count}"
            )
        cls_tokens = self.model.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat((cls_tokens, tokens), dim=1)
        tokens = tokens + self.model.pos_embedding[:, : token_count + 1]
        tokens = self.model.dropout(tokens)
        tokens = self.model.transformer(tokens)
        features = self.model.to_latent(tokens[:, 0])
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise RuntimeError(
                "Released SpectralFormer returned an unexpected final feature shape: "
                f"{tuple(features.shape)}"
            )
        return features

    def classify_features(self, features: torch.Tensor) -> torch.Tensor:
        """Apply the released, unchanged LayerNorm-plus-linear classification head."""
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError(
                f"Expected pooled features [B, {self.feature_dim}], got {tuple(features.shape)}"
            )
        return self.model.mlp_head(features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classify_features(self.forward_features(x))
