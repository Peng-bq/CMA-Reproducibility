"""Non-invasive adapter around the released CenterMamba network definition."""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import importlib
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


def original_code_root() -> Path:
    return external_root("CMA_CENTERMAMBA_CODE", "CenterMamba-main/code")


def load_original_centermamba_class():
    code_root = original_code_root()
    if not (code_root / "CenterMamba.py").is_file():
        raise FileNotFoundError(f"Missing released CenterMamba definition: {code_root}")
    value = str(code_root)
    if value not in sys.path:
        sys.path.insert(0, value)
    module = importlib.import_module("CenterMamba")
    return module.CenterMamba


class CenterMambaAdapter(nn.Module):
    """Validate fixed-band input while preserving the released model behavior."""

    SOFTMAX_MODES = ("released", "legacy_explicit", "corrected_gating")

    def __init__(
        self, *, in_features: int, hidden_dim: int, num_classes: int,
        softmax_mode: str = "released",
    ) -> None:
        super().__init__()
        if in_features < 1 or hidden_dim < 1 or num_classes < 2:
            raise ValueError("Invalid CenterMamba dimensions")
        self.in_features = int(in_features)
        if softmax_mode not in self.SOFTMAX_MODES:
            raise ValueError(f"Unknown softmax mode: {softmax_mode}")
        self.softmax_mode = softmax_mode
        model_class = load_original_centermamba_class()
        self.model = model_class(
            in_features=self.in_features,
            hidden_dim=int(hidden_dim),
            num_classes=int(num_classes),
        )

    @contextmanager
    def _explicit_softmax_policy(self):
        if self.softmax_mode == "released":
            yield
            return
        original = F.softmax

        def explicit_softmax(input_tensor, dim=None, *args, **kwargs):
            if dim is not None:
                return original(input_tensor, dim=dim, *args, **kwargs)
            if input_tensor.ndim != 4 or input_tensor.shape[1] != 1:
                raise RuntimeError(f"Unexpected implicit CenterMamba softmax shape: {tuple(input_tensor.shape)}")
            if self.softmax_mode == "legacy_explicit":
                return original(input_tensor, dim=1, *args, **kwargs)
            if input_tensor.shape[2] == 1:
                return original(input_tensor, dim=-1, *args, **kwargs)
            shape = input_tensor.shape
            return original(input_tensor.flatten(2), dim=-1, *args, **kwargs).reshape(shape)

        F.softmax = explicit_softmax
        try:
            yield
        finally:
            F.softmax = original

    def _validate_input(self, x: torch.Tensor) -> None:
        if x.ndim != 4 or x.shape[1] != self.in_features:
            raise ValueError(
                f"CenterMamba expects [B, {self.in_features}, H, W], got {tuple(x.shape)}"
            )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the released model's pooled feature immediately before classification."""
        self._validate_input(x)
        with self._explicit_softmax_policy():
            features = self.model.stem(x)
            features = self.model.cnn_blocks(features)
            features = self.model.lss(features)
            features = self.model.cls_head[0](features)
            return self.model.cls_head[1](features)

    def classify_features(self, features: torch.Tensor) -> torch.Tensor:
        """Apply the unchanged released linear classifier to pooled features."""
        if features.ndim != 2:
            raise ValueError(f"Expected pooled features [B, D], got {tuple(features.shape)}")
        return self.model.cls_head[2](features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classify_features(self.forward_features(x))
