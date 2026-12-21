from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import hashlib
import json
from pathlib import Path

import numpy as np


def make_stratified_split(
    labels: np.ndarray,
    *,
    train_per_class: int | float,
    val_per_class: int | float,
    seed: int,
    test_per_class: int | None = None,
    minimum_per_class: int = 1,
) -> dict[str, np.ndarray]:
    """Create deterministic stratified coordinate splits (background=0).

    Values in ``(0, 1)`` are interpreted as per-class fractions; integers are
    interpreted as fixed per-class counts.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    result: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    classes = np.unique(labels)
    classes = classes[classes > 0]
    if classes.size == 0:
        raise ValueError("No labeled pixels found")

    def count_for(value: int | float, population: int) -> int:
        if isinstance(value, float) and 0 < value < 1:
            return max(minimum_per_class, int(round(population * value)))
        count = int(value)
        if count < 1:
            raise ValueError("Per-class split counts must be positive")
        return count

    for class_id in classes:
        coordinates = np.argwhere(labels == class_id)
        order = rng.permutation(len(coordinates))
        coordinates = coordinates[order]
        train_count = count_for(train_per_class, len(coordinates))
        val_count = count_for(val_per_class, len(coordinates))
        required = train_count + val_count + (test_per_class or 1)
        if len(coordinates) < required:
            raise ValueError(f"Class {class_id} has {len(coordinates)} samples, requires {required}")
        result["train"].append(coordinates[:train_count])
        result["val"].append(coordinates[train_count : train_count + val_count])
        test = coordinates[train_count + val_count :]
        if test_per_class is not None:
            test = test[:test_per_class]
        result["test"].append(test)

    return {
        name: np.concatenate(parts, axis=0).astype(np.int32, copy=False)
        for name, parts in result.items()
    }


def split_digest(split: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in ("train", "val", "test"):
        digest.update(name.encode("utf-8"))
        digest.update(np.ascontiguousarray(split[name]).tobytes())
    return digest.hexdigest()


def save_split(path: str | Path, split: dict[str, np.ndarray], metadata: dict[str, object]) -> str:
    path = resolve_asset_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = split_digest(split)
    payload = {**metadata, "sha256": digest}
    np.savez_compressed(path, **split, metadata_json=json.dumps(payload, sort_keys=True))
    return digest


def load_split(
    path: str | Path,
    *,
    expected_digest: str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Load a saved coordinate split and verify its stored digest.

    The strict digest check prevents a preregistered spatial split from being
    replaced silently between baseline and adapter runs.
    """
    path = resolve_asset_path(path)
    with np.load(path, allow_pickle=False) as payload:
        required = {"train", "val", "test", "metadata_json"}
        missing = required.difference(payload.files)
        if missing:
            raise ValueError(f"Split file is missing fields: {sorted(missing)}")
        split = {
            name: np.asarray(payload[name]).astype(np.int32, copy=False)
            for name in ("train", "val", "test")
        }
        raw_metadata = payload["metadata_json"].item()

    try:
        metadata = json.loads(str(raw_metadata))
    except json.JSONDecodeError as error:
        raise ValueError("Split metadata_json is not valid JSON") from error
    if not isinstance(metadata, dict):
        raise ValueError("Split metadata_json must decode to an object")

    observed_digest = split_digest(split)
    stored_digest = metadata.get("sha256")
    if stored_digest != observed_digest:
        raise ValueError(
            f"Split digest mismatch: stored {stored_digest}, observed {observed_digest}"
        )
    if expected_digest is not None and observed_digest != expected_digest:
        raise ValueError(
            f"Split digest mismatch: expected {expected_digest}, observed {observed_digest}"
        )
    return split, metadata
