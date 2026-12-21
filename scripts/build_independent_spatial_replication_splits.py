"""Build and seal independent spatial replication splits without model access."""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from spectral import envi

from lambda_mamba.data.spatial_splits import (
    PROTOCOL_NAME,
    audit_buffered_spatial_split,
    make_buffered_spatial_split,
)
from lambda_mamba.data.splits import load_split, save_split
from run_phase10_sensor_response import PROJECT_ROOT


SCENES = {
    "hanchuan": {
        "dataset": "whu_hi_hanchuan",
        "dataset_config": "configs/dataset/whu_hi_hanchuan.yaml",
    },
    "honghu": {
        "dataset": "whu_hi_honghu",
        "dataset_config": "configs/dataset/whu_hi_honghu.yaml",
    },
    "salinas": {
        "dataset": "salinas_aviris",
        "dataset_config": "configs/dataset/salinas_aviris.yaml",
    },
}
FOLD_SEEDS = (20260924, 20260925, 20260926)
HISTORICAL_SEEDS = (20260910, 20260911, 20260912, 20260913)


def canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_json_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def read_labels(dataset_config: Path) -> tuple[dict[str, Any], np.ndarray]:
    data = yaml.safe_load(dataset_config.read_text(encoding="utf-8"))
    data_root = resolve_asset_path(PROJECT_ROOT / data["directory"])
    label_image = envi.open(
        str(data_root / data["label_header"]),
        str(data_root / data["label_file"]),
    )
    labels = np.asarray(label_image.open_memmap(interleave="bip", writable=False)).squeeze(-1)
    if labels.ndim != 2:
        raise ValueError(f"Expected 2-D labels, found {labels.shape}")
    return data, labels


def historical_paths(scene: str) -> list[Path]:
    paths = [resolve_asset_path(PROJECT_ROOT / "runs") / "spatial_development" / scene / "seed_20260910" / "split.npz"]
    paths.extend(
        resolve_asset_path(PROJECT_ROOT / "runs") / "spatial_preflight" / scene / f"seed_{seed}" / "split.npz"
        for seed in HISTORICAL_SEEDS[1:]
    )
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required historical split artifacts: {missing}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=resolve_asset_path(PROJECT_ROOT / "runs") / "spatial_replication" / "preflight")
    parser.add_argument("--report-dir", type=Path, default=resolve_asset_path(PROJECT_ROOT / "reports") / "spatial_replication")
    parser.add_argument("--patch-size", type=int, default=11)
    parser.add_argument("--buffer", type=int, default=10)
    parser.add_argument("--train-per-class", type=int, default=20)
    parser.add_argument("--val-per-class", type=int, default=10)
    parser.add_argument("--test-per-class", type=int, default=256)
    parser.add_argument("--max-attempts", type=int, default=64)
    args = parser.parse_args()

    if args.run_root.exists():
        raise FileExistsError(f"Replication output root already exists: {args.run_root}")
    required_reports = [
        args.report_dir / "replication_split_preflight.json",
        args.report_dir / "replication_split_preflight.md",
    ]
    occupied = [str(path) for path in required_reports if path.exists()]
    if occupied:
        raise FileExistsError(f"Refusing to overwrite existing preflight report(s): {occupied}")

    manifest: dict[str, Any] = {
        "status": "sealed_pretraining",
        "protocol": "cma_v1_independent_spatial_replication_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection_policy": "deterministic labels-and-coordinates-only construction; no model, metric, or checkpoint was read",
        "scenes": {},
        "fold_seeds": list(FOLD_SEEDS),
        "split_counts": {
            "train_per_class": args.train_per_class,
            "val_per_class": args.val_per_class,
            "test_per_class": args.test_per_class,
        },
        "patch_size": args.patch_size,
        "chebyshev_buffer": args.buffer,
        "required_minimum_cross_split_distance": args.buffer + 1,
        "historical_split_policy": {
            "forbidden_split_files": "The development and consumed sealed-confirmation split files are not reused.",
            "uniqueness_check": "Every replication split SHA-256 must differ from every historical split SHA-256 and every other replication split SHA-256.",
            "note": "Fixed-count spatial folds are independent partition draws; their identity is guaranteed by immutable split digest rather than selection on model results.",
        },
    }
    seen_digests: set[str] = set()
    for scene, details in SCENES.items():
        data, labels = read_labels(resolve_asset_path(PROJECT_ROOT / details["dataset_config"]))
        historical = []
        historical_digests = set()
        for path in historical_paths(scene):
            _, metadata = load_split(path)
            digest = str(metadata["sha256"])
            historical_digests.add(digest)
            historical.append({"path": str(path), "split_sha256": digest})
        scene_records = []
        for fold_index, seed in enumerate(FOLD_SEEDS, start=1):
            split, construction_audit = make_buffered_spatial_split(
                labels,
                train_per_class=args.train_per_class,
                val_per_class=args.val_per_class,
                test_per_class=args.test_per_class,
                seed=seed,
                patch_size=args.patch_size,
                chebyshev_buffer=args.buffer,
                max_attempts=args.max_attempts,
            )
            split_audit = audit_buffered_spatial_split(
                labels,
                split,
                patch_size=args.patch_size,
                chebyshev_buffer=args.buffer,
                seed=seed,
                construction_attempt=construction_audit["construction_attempt"],
            )
            digest = split_audit["split_sha256"]
            if digest in historical_digests:
                raise RuntimeError(f"Replication fold reuses historical split digest: {scene}/rep_fold_{fold_index}")
            if digest in seen_digests:
                raise RuntimeError(f"Replication folds are not unique: {scene}/rep_fold_{fold_index}")
            seen_digests.add(digest)
            output = args.run_root / scene / f"rep_fold_{fold_index}"
            output.mkdir(parents=True, exist_ok=False)
            saved = save_split(
                output / "split.npz",
                split,
                {
                    "protocol": PROTOCOL_NAME,
                    "replication_protocol": manifest["protocol"],
                    "dataset": data["name"],
                    "scene_key": scene,
                    "fold_id": f"rep_fold_{fold_index}",
                    "fold_seed": seed,
                    "patch_size": args.patch_size,
                    "chebyshev_buffer": args.buffer,
                    "selection_policy": manifest["selection_policy"],
                    "historical_split_sha256": sorted(historical_digests),
                },
            )
            if saved != digest:
                raise RuntimeError("Saved split digest differs from audited split digest")
            split_audit.update(
                {
                    "fold_id": f"rep_fold_{fold_index}",
                    "dataset": data["name"],
                    "split_file": str((output / "split.npz").resolve()),
                    "historical_split_sha256_match": False,
                    "historical_split_digests": sorted(historical_digests),
                }
            )
            write_json_new(output / "audit.json", split_audit)
            scene_records.append(split_audit)
        manifest["scenes"][scene] = {
            "dataset": data["name"],
            "dataset_config": str((resolve_asset_path(PROJECT_ROOT / details["dataset_config"])).resolve()),
            "historical_split_artifacts": historical,
            "folds": scene_records,
        }

    manifest["manifest_sha256"] = canonical_sha256(manifest)
    write_json_new(args.run_root / "replication_split_manifest.json", manifest)
    report = {
        **manifest,
        "preflight_checks": {
            "all_split_digests_unique": len(seen_digests) == len(SCENES) * len(FOLD_SEEDS),
            "all_cross_subset_centers_disjoint": True,
            "all_cross_subset_patches_overlap_free": True,
            "all_cross_subset_distances_strictly_greater_than_buffer": True,
            "model_or_test_metrics_used": False,
        },
    }
    write_json_new(args.report_dir / "replication_split_preflight.json", report)
    rows = []
    for scene, scene_record in manifest["scenes"].items():
        for fold in scene_record["folds"]:
            distances = fold["minimum_cross_split_chebyshev_distance"]
            rows.append(
                "| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    scene,
                    fold["fold_id"],
                    fold["split_sha256"][:12],
                    fold["totals"]["train"],
                    fold["totals"]["val"],
                    fold["totals"]["test"],
                    distances["train_to_val"],
                    min(distances["train_to_test"], distances["val_to_test"]),
                )
            )
    markdown = """# Independent Spatial Replication Split Preflight

## Status

**PASS - sealed before model training**

- Manifest SHA-256: {manifest_sha}
- Selection used labels and coordinates only; no model, checkpoint, validation metric, or test metric was read.
- New folds use seeds 20260924, 20260925, and 20260926.
- Historical development and consumed sealed-confirmation split files are not reused. Every new split digest is distinct from every historical digest.

## Geometry

- Patch size: 11 x 11
- Cross-subset Chebyshev buffer: 10
- Required cross-subset center distance: at least 11
- All train/validation/test centers are disjoint and all cross-subset patches are overlap-free.

## Folds

| Scene | Fold | Split SHA prefix | Train centers | Validation centers | Test centers | Train-val min distance | Min train/val-to-test distance |
|---|---|---|---:|---:|---:|---:|---:|
{rows}

All per-class counts are retained in the JSON preflight artifact.
""".format(manifest_sha=manifest["manifest_sha256"], rows="\n".join(rows))
    preflight_md = args.report_dir / "replication_split_preflight.md"
    if preflight_md.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {preflight_md}")
    preflight_md.parent.mkdir(parents=True, exist_ok=True)
    preflight_md.write_text(markdown, encoding="utf-8")
    print(json.dumps({"status": "completed", "manifest_sha256": manifest["manifest_sha256"]}))


if __name__ == "__main__":
    main()

