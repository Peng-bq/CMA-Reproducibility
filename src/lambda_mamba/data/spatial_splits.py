"""Deterministic, auditable spatial splits for patch-based HSI experiments.

This module is deliberately separate from :mod:`lambda_mamba.data.splits`.
The legacy stratified random split is part of already-run experiment protocols
and must not change when a spatially buffered confirmation experiment is added.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from .splits import split_digest


SPLIT_NAMES = ("train", "val", "test")
PROTOCOL_NAME = "buffered_spatial_fixed_count_v1"


class SpatialSplitInfeasibleError(ValueError):
    """Raised when an exact buffered split cannot be constructed.

    ``diagnostics`` is JSON-serializable and records the best availability seen
    for each stage/class.  Failure never reduces the requested buffer or sample
    counts implicitly.
    """

    def __init__(self, message: str, diagnostics: Mapping[str, Any]) -> None:
        self.diagnostics = dict(diagnostics)
        super().__init__(f"{message}: {json.dumps(self.diagnostics, sort_keys=True)}")


def _validate_labels(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels)
    if labels.ndim != 2:
        raise ValueError(f"labels must be a 2-D array, got shape {labels.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must have an integer dtype (background=0)")
    classes = np.unique(labels)
    classes = classes[classes > 0].astype(np.int64, copy=False)
    if classes.size == 0:
        raise ValueError("No labeled pixels found")
    return labels, classes


def _validate_geometry(patch_size: int, chebyshev_buffer: int | None) -> int:
    if isinstance(patch_size, bool) or not isinstance(patch_size, (int, np.integer)):
        raise ValueError("patch_size must be an integer")
    patch_size = int(patch_size)
    if patch_size < 1 or patch_size % 2 != 1:
        raise ValueError("patch_size must be a positive odd integer")
    minimum_buffer = patch_size - 1
    if chebyshev_buffer is None:
        chebyshev_buffer = minimum_buffer
    if isinstance(chebyshev_buffer, bool) or not isinstance(
        chebyshev_buffer, (int, np.integer)
    ):
        raise ValueError("chebyshev_buffer must be an integer")
    chebyshev_buffer = int(chebyshev_buffer)
    if chebyshev_buffer < minimum_buffer:
        raise ValueError(
            f"chebyshev_buffer={chebyshev_buffer} cannot guarantee non-overlapping "
            f"{patch_size}x{patch_size} patches; it must be >= {minimum_buffer}"
        )
    return chebyshev_buffer


def _counts_by_class(
    value: int | Mapping[int | str, int] | None,
    classes: np.ndarray,
    *,
    field: str,
    allow_none: bool = False,
) -> dict[int, int] | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{field} is required")

    if isinstance(value, Mapping):
        normalized: dict[int, int] = {}
        for raw_class, raw_count in value.items():
            try:
                class_id = int(raw_class)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{field} contains invalid class id {raw_class!r}") from error
            if isinstance(raw_count, bool) or not isinstance(raw_count, (int, np.integer)):
                raise ValueError(f"{field}[{class_id}] must be an integer")
            normalized[class_id] = int(raw_count)
        missing = [int(class_id) for class_id in classes if int(class_id) not in normalized]
        extras = sorted(set(normalized).difference(int(class_id) for class_id in classes))
        if missing or extras:
            raise ValueError(f"{field} class keys mismatch: missing={missing}, extras={extras}")
        counts = normalized
    else:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{field} must be a fixed integer count or per-class mapping")
        counts = {int(class_id): int(value) for class_id in classes}

    invalid = {class_id: count for class_id, count in counts.items() if count < 1}
    if invalid:
        raise ValueError(f"{field} counts must be positive: {invalid}")
    return counts


def _dilate_centers(center_mask: np.ndarray, radius: int) -> np.ndarray:
    if not center_mask.any():
        return np.zeros_like(center_mask, dtype=bool)
    size = 2 * radius + 1
    return maximum_filter(center_mask.astype(np.uint8), size=size, mode="constant", cval=0) > 0


def _compact_sample(coordinates: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """Select a deterministic compact group around a seeded candidate anchor."""
    if len(coordinates) < count:
        raise ValueError("_compact_sample called without enough coordinates")
    anchor = coordinates[int(rng.integers(0, len(coordinates)))]
    delta = np.abs(coordinates.astype(np.int64) - anchor.astype(np.int64))
    chebyshev = delta.max(axis=1)
    squared_euclidean = np.square(delta).sum(axis=1)
    # Primary: Chebyshev distance.  The remaining keys make every tie stable
    # across machines and NumPy invocations.
    order = np.lexsort(
        (coordinates[:, 1], coordinates[:, 0], squared_euclidean, chebyshev)
    )
    return coordinates[order[:count]].astype(np.int32, copy=False)


def _class_counts(labels: np.ndarray, mask: np.ndarray, classes: np.ndarray) -> dict[str, int]:
    return {
        str(int(class_id)): int(np.count_nonzero(mask & (labels == class_id)))
        for class_id in classes
    }


def _minimum_cross_distance(first: np.ndarray, second: np.ndarray) -> int:
    distances, _ = cKDTree(first.astype(np.float64)).query(
        second.astype(np.float64), k=1, p=np.inf
    )
    return int(np.min(distances))


def audit_buffered_spatial_split(
    labels: np.ndarray,
    split: Mapping[str, np.ndarray],
    *,
    patch_size: int,
    chebyshev_buffer: int | None = None,
    seed: int | None = None,
    construction_attempt: int | None = None,
    buffer_excluded: Mapping[str, Mapping[str, int]] | None = None,
    eligible_unassigned: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Validate a split and return a JSON-serializable audit record.

    Validation covers coordinate shape/range, labeled centers, center
    exclusivity, and the configured cross-split Chebyshev separation.
    """
    labels, classes = _validate_labels(labels)
    chebyshev_buffer = _validate_geometry(patch_size, chebyshev_buffer)
    normalized: dict[str, np.ndarray] = {}
    for name in SPLIT_NAMES:
        if name not in split:
            raise ValueError(f"split is missing {name!r}")
        coordinates = np.asarray(split[name])
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError(f"split[{name!r}] must have shape [N, 2]")
        if len(coordinates) == 0:
            raise ValueError(f"split[{name!r}] must not be empty")
        if not np.issubdtype(coordinates.dtype, np.integer):
            raise ValueError(f"split[{name!r}] coordinates must be integers")
        coordinates = coordinates.astype(np.int32, copy=False)
        in_bounds = (
            (coordinates[:, 0] >= 0)
            & (coordinates[:, 0] < labels.shape[0])
            & (coordinates[:, 1] >= 0)
            & (coordinates[:, 1] < labels.shape[1])
        )
        if not np.all(in_bounds):
            raise ValueError(f"split[{name!r}] contains out-of-bounds coordinates")
        if np.any(labels[coordinates[:, 0], coordinates[:, 1]] <= 0):
            raise ValueError(f"split[{name!r}] contains background coordinates")
        if len(np.unique(coordinates, axis=0)) != len(coordinates):
            raise ValueError(f"split[{name!r}] contains duplicate centers")
        normalized[name] = coordinates

    minimum_distances: dict[str, int] = {}
    for left_index, left in enumerate(SPLIT_NAMES):
        for right in SPLIT_NAMES[left_index + 1 :]:
            distance = _minimum_cross_distance(normalized[left], normalized[right])
            minimum_distances[f"{left}_to_{right}"] = distance
            if distance <= chebyshev_buffer:
                raise ValueError(
                    f"{left}/{right} centers violate Chebyshev buffer: "
                    f"minimum distance {distance} <= {chebyshev_buffer}"
                )

    population = {
        str(int(class_id)): int(np.count_nonzero(labels == class_id)) for class_id in classes
    }
    per_class: dict[str, dict[str, int]] = {}
    for class_id in classes:
        key = str(int(class_id))
        record = {"population": population[key]}
        for name in SPLIT_NAMES:
            coordinates = normalized[name]
            record[name] = int(
                np.count_nonzero(labels[coordinates[:, 0], coordinates[:, 1]] == class_id)
            )
        if buffer_excluded is not None:
            record["buffer_excluded_after_train"] = int(
                buffer_excluded.get("after_train", {}).get(key, 0)
            )
            record["buffer_excluded_after_val"] = int(
                buffer_excluded.get("after_val", {}).get(key, 0)
            )
            record["buffer_excluded_total"] = (
                record["buffer_excluded_after_train"]
                + record["buffer_excluded_after_val"]
            )
        if eligible_unassigned is not None:
            record["eligible_unassigned"] = int(eligible_unassigned.get(key, 0))
        per_class[key] = record

    totals: dict[str, int] = {
        "population": int(np.count_nonzero(labels > 0)),
        **{name: int(len(normalized[name])) for name in SPLIT_NAMES},
    }
    if buffer_excluded is not None:
        for stage in ("after_train", "after_val"):
            totals[f"buffer_excluded_{stage}"] = int(sum(buffer_excluded.get(stage, {}).values()))
        totals["buffer_excluded_total"] = (
            totals["buffer_excluded_after_train"] + totals["buffer_excluded_after_val"]
        )
    if eligible_unassigned is not None:
        totals["eligible_unassigned"] = int(sum(eligible_unassigned.values()))

    return {
        "protocol": PROTOCOL_NAME,
        "seed": None if seed is None else int(seed),
        "construction_attempt": construction_attempt,
        "patch_size": int(patch_size),
        "patch_radius": int(patch_size) // 2,
        "chebyshev_buffer": chebyshev_buffer,
        "required_minimum_cross_split_distance": chebyshev_buffer + 1,
        "minimum_cross_split_chebyshev_distance": minimum_distances,
        "centers_disjoint": True,
        "patch_overlap_free": True,
        "split_sha256": split_digest(normalized),
        "totals": totals,
        "per_class": per_class,
    }


def make_buffered_spatial_split(
    labels: np.ndarray,
    *,
    train_per_class: int | Mapping[int | str, int],
    val_per_class: int | Mapping[int | str, int],
    test_per_class: int | Mapping[int | str, int] | None,
    seed: int,
    patch_size: int = 11,
    chebyshev_buffer: int | None = None,
    max_attempts: int = 64,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Construct exact class-balanced splits with non-overlapping patches.

    Splits are built in train/val/test order.  Within a split, centers may be
    neighbors; before constructing the next split, all locations within the
    configured Chebyshev radius are removed.  For an odd ``patch_size``, a
    buffer of ``patch_size - 1`` is the exact minimum that prevents any two
    patches from different splits from sharing a spatial pixel.

    ``test_per_class=None`` assigns every remaining eligible labeled center to
    test (and still requires at least one test center for every class).
    """
    labels, classes = _validate_labels(labels)
    chebyshev_buffer = _validate_geometry(patch_size, chebyshev_buffer)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, (int, np.integer)):
        raise ValueError("max_attempts must be an integer")
    max_attempts = int(max_attempts)
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")

    requested = {
        "train": _counts_by_class(train_per_class, classes, field="train_per_class"),
        "val": _counts_by_class(val_per_class, classes, field="val_per_class"),
        "test": _counts_by_class(
            test_per_class, classes, field="test_per_class", allow_none=True
        ),
    }
    labeled_mask = labels > 0
    population = _class_counts(labels, labeled_mask, classes)
    best_available: dict[str, dict[str, int]] = {name: {} for name in SPLIT_NAMES}
    last_shortage: dict[str, Any] | None = None

    for attempt in range(max_attempts):
        # SeedSequence avoids relying on Python's randomized hash and makes an
        # attempt reproducible without sharing mutable RNG state with callers.
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), attempt]))
        available = labeled_mask.copy()
        selected: dict[str, np.ndarray] = {}
        excluded: dict[str, dict[str, int]] = {}
        failed = False

        for stage_index, name in enumerate(SPLIT_NAMES):
            available_counts = _class_counts(labels, available, classes)
            for key, count in available_counts.items():
                best_available[name][key] = max(best_available[name].get(key, 0), count)

            required_counts = requested[name]
            if required_counts is None:
                shortages = {
                    key: {"available": count, "required": 1}
                    for key, count in available_counts.items()
                    if count < 1
                }
            else:
                shortages = {
                    str(class_id): {
                        "available": available_counts[str(class_id)],
                        "required": count,
                    }
                    for class_id, count in required_counts.items()
                    if available_counts[str(class_id)] < count
                }
            if shortages:
                last_shortage = {"attempt": attempt, "stage": name, "classes": shortages}
                failed = True
                break

            stage_parts: list[np.ndarray] = []
            for class_id in classes:
                coordinates = np.argwhere(available & (labels == class_id))
                if required_counts is None:
                    chosen = coordinates.astype(np.int32, copy=False)
                else:
                    chosen = _compact_sample(
                        coordinates, required_counts[int(class_id)], rng
                    )
                stage_parts.append(chosen)
            selected[name] = np.concatenate(stage_parts, axis=0).astype(np.int32, copy=False)

            if stage_index < len(SPLIT_NAMES) - 1:
                center_mask = np.zeros(labels.shape, dtype=bool)
                center_mask[tuple(selected[name].T)] = True
                blocked = _dilate_centers(center_mask, chebyshev_buffer)
                next_available = available & ~blocked
                selected_mask = np.zeros(labels.shape, dtype=bool)
                selected_mask[tuple(selected[name].T)] = True
                buffer_only = available & blocked & ~selected_mask
                excluded[f"after_{name}"] = _class_counts(
                    labels, buffer_only, classes
                )
                available = next_available

        if failed:
            continue

        # At this point ``available`` is the post-val candidate mask.  Fixed
        # test counts can leave valid points unused; they are not misreported as
        # buffer exclusions.
        post_val_counts = _class_counts(labels, available, classes)
        test_counts = {
            str(int(class_id)): int(
                np.count_nonzero(
                    labels[selected["test"][:, 0], selected["test"][:, 1]] == class_id
                )
            )
            for class_id in classes
        }
        eligible_unassigned = {
            key: post_val_counts[key] - test_counts[key] for key in post_val_counts
        }
        audit = audit_buffered_spatial_split(
            labels,
            selected,
            patch_size=patch_size,
            chebyshev_buffer=chebyshev_buffer,
            seed=int(seed),
            construction_attempt=attempt,
            buffer_excluded=excluded,
            eligible_unassigned=eligible_unassigned,
        )
        audit["max_attempts"] = max_attempts
        audit["requested_per_class"] = {
            name: (
                "all_remaining" if counts is None else {str(key): value for key, value in counts.items()}
            )
            for name, counts in requested.items()
        }
        return selected, audit

    diagnostics = {
        "protocol": PROTOCOL_NAME,
        "seed": int(seed),
        "patch_size": int(patch_size),
        "chebyshev_buffer": chebyshev_buffer,
        "attempts": max_attempts,
        "population_per_class": population,
        "best_available_per_stage_and_class": best_available,
        "last_shortage": last_shortage,
        "requested_per_class": {
            name: (
                "all_remaining" if counts is None else {str(key): value for key, value in counts.items()}
            )
            for name, counts in requested.items()
        },
    }
    raise SpatialSplitInfeasibleError(
        "Unable to construct the exact buffered spatial split; no count or buffer was relaxed",
        diagnostics,
    )


def make_buffered_spatial_split_from_config(
    labels: np.ndarray,
    *,
    split_config: Mapping[str, Any],
    patch_size: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Config-facing adapter used by future HanChuan/HongHu/Salinas runners.

    Expected YAML shape::

        split:
          protocol: buffered_spatial_fixed_count_v1
          train_per_class: 20
          val_per_class: 10
          test_per_class: 256       # or null for all eligible pixels
          chebyshev_buffer: 10      # minimum for patch_size: 11
          max_attempts: 64
    """
    protocol = split_config.get("protocol")
    if protocol != PROTOCOL_NAME:
        raise ValueError(f"Expected split.protocol={PROTOCOL_NAME!r}, got {protocol!r}")
    return make_buffered_spatial_split(
        labels,
        train_per_class=split_config.get("train_per_class"),
        val_per_class=split_config.get("val_per_class"),
        test_per_class=split_config.get("test_per_class"),
        seed=seed,
        patch_size=patch_size,
        chebyshev_buffer=split_config.get("chebyshev_buffer"),
        max_attempts=split_config.get("max_attempts", 64),
    )


__all__: Sequence[str] = (
    "PROTOCOL_NAME",
    "SpatialSplitInfeasibleError",
    "audit_buffered_spatial_split",
    "make_buffered_spatial_split",
    "make_buffered_spatial_split_from_config",
)
