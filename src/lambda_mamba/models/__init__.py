
from cma_paths import workspace_root, resolve_asset_path, external_root
from .lambda_spectral import LambdaSpectralClassifier, compute_scan_gaps
from .conditional_missingness_adapter import (
    ConditionalMissingnessAdapter,
    DESCRIPTOR_NAMES,
    compute_missingness_descriptor,
)

__all__ = [
    "LambdaSpectralClassifier",
    "compute_scan_gaps",
    "ConditionalMissingnessAdapter",
    "DESCRIPTOR_NAMES",
    "compute_missingness_descriptor",
]

# Optional authorized implementations remain outside this checkout.
import os as _os
from pathlib import Path as _Path
if _os.environ.get("CMA_OPTIONAL_MODELS_DIR"):
    __path__.append(str(_Path(_os.environ["CMA_OPTIONAL_MODELS_DIR"]).expanduser().resolve()))
