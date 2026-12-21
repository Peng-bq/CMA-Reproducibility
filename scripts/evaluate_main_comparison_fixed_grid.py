"""Seal and evaluate the JPRS main comparison on one fixed test grid.

This remediation evaluator does not retrain or select any method.  It reuses
the already sealed CenterMamba B0/CMA and HIIL fixed-mask results, and evaluates
the remaining frozen comparators on the exact same scene/fold/model-seed/
mask-seed cells.  Scene is the inferential cluster; overlapping spatial folds
remain descriptive replicates.
"""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import evaluate_classifier_only_spatial_replication as classifier_eval
import evaluate_cma_v1_spatial_replication as replication
import evaluate_final_model_confirmation as final_eval
import evaluate_jprs_fixed_mask_metrics as fixed_eval
import evaluate_soft_preservation_baseline as soft_eval
from lambda_mamba.data.deterministic_imputation import (
    DeterministicImputationDataset,
    reconstruct_to_canonical_grid,
)
from lambda_mamba.data.envi_dataset import collate_hyperspectral
from lambda_mamba.engine.metrics import classification_metrics
from lambda_mamba.models.ordinary_conditional_adapter import OrdinaryConditionalAdapter
from run_conditional_missingness_adapter import load_legacy_checkpoint
from run_phase10_sensor_response import move_view, seed_everything


PROJECT_ROOT = replication.PROJECT_ROOT
OUT = resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/main_comparison_fixed_grid_v1")
MANIFEST = OUT / "main_comparison_fixed_grid_protocol_manifest.json"
AMENDMENT = OUT / "main_comparison_fixed_grid_runtime_amendment_v1.json"
AMENDMENT_V2 = OUT / "main_comparison_fixed_grid_runtime_amendment_v2.json"
AMENDMENT_V3 = OUT / "main_comparison_fixed_grid_numerical_tolerance_amendment_v3.json"
PROTOCOL_ID = "main_comparison_fixed_grid_v1"
BOOTSTRAP_SEED = 20260921
BOOTSTRAP_RESAMPLES = 10_000
BATCH_SIZE = 16
NUM_WORKERS = 2

MASK_SEEDS = (927639112, 965152041, 1242469985, 174464845, 172390014)
CONDITIONS = {
    "random_drop_30": ("random_drop", 0.30, "seen"),
    "contiguous_drop_20": ("contiguous_drop", 0.20, "seen"),
    "random_drop_10": ("random_drop", 0.10, "unseen_severity"),
    "random_drop_50": ("random_drop", 0.50, "unseen_severity"),
    "contiguous_drop_10": ("contiguous_drop", 0.10, "unseen_severity"),
    "contiguous_drop_30": ("contiguous_drop", 0.30, "unseen_severity"),
}
REUSED_METHODS = ("b0", "cma", "hiil")
EVALUATED_METHODS = (
    "b1_full_mixed",
    "classifier_only",
    "ordinary_adapter",
    "soft_preservation",
    "linear_interpolation",
    "nearest_interpolation",
)
METHODS = (*REUSED_METHODS, *EVALUATED_METHODS)
METHOD_LABELS = {
    "b0": "B0 frozen baseline",
    "linear_interpolation": "Linear interpolation",
    "nearest_interpolation": "Nearest-neighbor interpolation",
    "hiil": "HIIL + CenterMamba",
    "b1_full_mixed": "B1 full mixed training",
    "classifier_only": "Classifier-only tuning",
    "ordinary_adapter": "Ordinary conditional adapter",
    "soft_preservation": "Soft-preservation adapter",
    "cma": "Mask-only CMA",
}
METRIC_NAMES = ("oa", "aa", "macro_f1", "kappa", "loss")


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_new_json(path: Path, payload: Any) -> None:
    _write_new(path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _write_state(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _relative(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))


def _file_record(path: Path) -> dict[str, str]:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": _relative(path), "sha256": _sha256(path)}


def _fold_number(value: Any) -> int:
    text = str(value)
    return int(text.rsplit("_", 1)[-1])


def _unit_key(scene: str, fold: Any, model_seed: Any) -> tuple[str, int, int]:
    return str(scene), _fold_number(fold), int(model_seed)


def _source_key(source: dict[str, Any]) -> tuple[str, int, int]:
    key = source.get("key", {})
    scene = key.get("scene", source.get("scene"))
    fold = key.get("fold", source.get("fold"))
    seed = key.get("initialization", source.get("init", source.get("initialization_seed")))
    return _unit_key(scene, fold, seed)


def _unique_map(items: list[dict[str, Any]], key_fn: Callable[[dict[str, Any]], tuple[str, int, int]], label: str) -> dict[tuple[str, int, int], dict[str, Any]]:
    result: dict[tuple[str, int, int], dict[str, Any]] = {}
    for item in items:
        key = key_fn(item)
        if key in result:
            raise ValueError(f"Duplicate {label} unit: {key}")
        result[key] = item
    if len(result) != 27:
        raise ValueError(f"Expected 27 {label} units, found {len(result)}")
    return result


def _build_sources() -> list[dict[str, Any]]:
    replication_manifest, _ = replication.verify_preregistration()
    replication_sources = replication.collect_sources(replication_manifest)
    final_sources = final_eval._center_sources()
    _, soft_sources = soft_eval._validate_training(load_splits=False)
    classifier_sources, _ = classifier_eval.sources()
    hiil_manifest = _read(resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/hiil_baseline_v1/hiil_evaluation_manifest.json"))
    hiil_sources = list(hiil_manifest["checkpoint_inventory"])

    rep_map = _unique_map(replication_sources, _source_key, "replication")
    final_map = _unique_map(final_sources, _source_key, "final-model")
    soft_map = _unique_map(soft_sources, _source_key, "soft-preservation")
    classifier_map = _unique_map(classifier_sources, _source_key, "classifier-only")
    hiil_map = _unique_map(
        hiil_sources,
        lambda item: _unit_key(item["scene"], item["fold"], item["model_seed"]),
        "HIIL",
    )

    expected = set(rep_map)
    for label, mapping in (
        ("final-model", final_map),
        ("soft-preservation", soft_map),
        ("classifier-only", classifier_map),
        ("HIIL", hiil_map),
    ):
        if set(mapping) != expected:
            raise ValueError(f"{label} scene/fold/seed grid differs from replication grid")

    bundles = []
    for key in sorted(expected):
        rep = rep_map[key]
        final = final_map[key]
        soft = soft_map[key]
        classifier = classifier_map[key]
        hiil = hiil_map[key]
        split_hashes = {
            str(rep["split_sha256"]),
            str(final["split_sha256"]),
            str(soft["split_sha256"]),
            str(classifier["report"]["split_sha256"]),
            str(hiil["split_sha256"]),
        }
        if len(split_hashes) != 1:
            raise ValueError(f"Split mismatch across methods for {key}: {split_hashes}")
        cma_checkpoint = final_eval.prior_mask.d0_paths(final)[1]
        ordinary_checkpoint = final_eval._center_ordinary_checkpoint(final)
        soft_checkpoint = soft_eval.training._unit_dir(soft) / f"soft_preservation_mask_only_{soft_eval.training.STEP}.pt"
        files = {
            "split": _file_record(resolve_asset_path(rep["split_path"])),
            "b0_checkpoint": _file_record(resolve_asset_path(rep["clean_checkpoint"])),
            "b1_checkpoint": _file_record(resolve_asset_path(rep["mixed_checkpoint"])),
            "cma_checkpoint": _file_record(cma_checkpoint),
            "ordinary_checkpoint": _file_record(ordinary_checkpoint),
            "soft_checkpoint": _file_record(soft_checkpoint),
            "classifier_checkpoint": _file_record(resolve_asset_path(classifier["checkpoint"])),
            "hiil_checkpoint": _file_record(resolve_asset_path(PROJECT_ROOT / hiil["checkpoint_path"])),
        }
        bundles.append({
            "key": {"scene": key[0], "fold": key[1], "model_seed": key[2]},
            "split_sha256": next(iter(split_hashes)),
            "files": files,
            "replication_source": rep,
            "final_source": final,
            "soft_source": soft,
            "classifier_source": classifier,
        })
    return bundles


def _dependency_paths() -> dict[str, Path]:
    return {
        "evaluator": Path(__file__).resolve(),
        "fixed_grid_evaluator": resolve_asset_path(fixed_eval.__file__).resolve(),
        "replication_evaluator": resolve_asset_path(replication.__file__).resolve(),
        "final_model_evaluator": resolve_asset_path(final_eval.__file__).resolve(),
        "soft_preservation_evaluator": resolve_asset_path(soft_eval.__file__).resolve(),
        "classifier_evaluator": resolve_asset_path(classifier_eval.__file__).resolve(),
        "corruption_implementation": resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/data/corruptions.py"),
        "imputation_implementation": resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/data/deterministic_imputation.py"),
        "metrics_implementation": resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/engine/metrics.py"),
    }


def _frozen_result_paths() -> dict[str, Path]:
    return {
        "fixed_grid_manifest": resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/fixed_mask_seed_evaluation_v1/fixed_mask_seed_protocol_manifest.json"),
        "fixed_grid_raw": resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/fixed_mask_seed_evaluation_v1/metrics_raw.csv"),
        "fixed_grid_clean_audit": resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/fixed_mask_seed_evaluation_v1/clean_equivalence_audit.csv"),
        "hiil_manifest": resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/hiil_baseline_v1/hiil_evaluation_manifest.json"),
        "hiil_raw": resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/hiil_baseline_v1/hiil_metrics_raw.csv"),
        "hiil_clean_audit": resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/hiil_baseline_v1/hiil_clean_drift_audit.csv"),
    }


def _manifest_payload(bundles: list[dict[str, Any]]) -> dict[str, Any]:
    fixed_manifest = _read(_frozen_result_paths()["fixed_grid_manifest"])
    if tuple(fixed_manifest.get("mask_seeds", [])) != MASK_SEEDS:
        raise ValueError("Frozen mask seeds differ from the established fixed grid")
    inventory = []
    for bundle in bundles:
        inventory.append({
            "key": bundle["key"],
            "split_sha256": bundle["split_sha256"],
            "files": bundle["files"],
        })
    return {
        "status": "SEALED_BEFORE_UNIFIED_MAIN_COMPARISON_INFERENCE",
        "protocol_id": PROTOCOL_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "resolve the JPRS main-comparison evaluation-grid mismatch without retraining or method selection",
        "methods": {
            "reused_from_prior_sealed_identical_grid": list(REUSED_METHODS),
            "new_frozen_checkpoint_inference": list(EVALUATED_METHODS),
        },
        "model_initialization_seeds": [20260911, 20260912, 20260913],
        "mask_seeds": list(MASK_SEEDS),
        "controlled_conditions": {
            name: {"corruption": kind, "severity": severity, "claim_group": family}
            for name, (kind, severity, family) in CONDITIONS.items()
        },
        "pairing": "every method uses the same scene, spatial fold, test center, model-seed identifier, condition, sample, and hash-derived mask realization",
        "preprocessing": "training-fold-only normalization from the matched frozen B0 source; no test-derived preprocessing",
        "inference_batch_size": BATCH_SIZE,
        "dataloader_workers": NUM_WORKERS,
        "statistics": {
            "atomic_pair": "scene/fold/model-seed/condition/mask-seed",
            "fold_aggregation": "equal mean across three model seeds, five masks, and the conditions in each family",
            "scene_aggregation": "equal mean over three overlapping spatial folds; folds are descriptive",
            "overall_aggregation": "equal mean over three scenes",
            "independent_cluster": "scene",
            "bootstrap": f"paired scene-cluster bootstrap with {BOOTSTRAP_RESAMPLES} resamples and seed {BOOTSTRAP_SEED}",
        },
        "claim_boundary": {
            "main_comparison": "controlled seen and unseen-severity corruptions only",
            "realistic_family": "reported separately; this protocol does not convert physically motivated synthetic masks into real sensor failures",
            "necessity": "hard gating is assessed as the mechanism for exact clean preservation, not as a universal maximizer of corrupted-input OA",
        },
        "source_inventory": inventory,
        "frozen_result_sha256": {name: _file_record(path) for name, path in _frozen_result_paths().items()},
        "dependency_sha256": {name: _file_record(path) for name, path in _dependency_paths().items()},
        "test_metrics_opened_by_this_protocol": False,
        "forbidden_after_seal": [
            "changing a checkpoint, split, mask seed, condition, preprocessing rule, aggregation rule, or method based on the new results",
            "dropping an unfavorable scene, fold, seed, mask, condition, or method",
            "retraining or tuning CMA-v1 or any comparator under this evaluation protocol",
        ],
    }


def seal() -> None:
    if MANIFEST.exists():
        payload = validate_manifest()
        print(json.dumps({"status": "ALREADY_SEALED", "semantic_sha256": payload["semantic_sha256"]}, indent=2))
        return
    bundles = _build_sources()
    payload = _manifest_payload(bundles)
    payload["semantic_sha256"] = _canonical(payload)
    _write_new_json(MANIFEST, payload)
    lines = [
        "# Unified JPRS main-comparison fixed-grid protocol",
        "",
        f"- Protocol: `{PROTOCOL_ID}`",
        f"- Semantic SHA-256: `{payload['semantic_sha256']}`",
        f"- File SHA-256: `{_sha256(MANIFEST)}`",
        f"- Units: `{len(bundles)}` scene/fold/model-seed cells",
        f"- Frozen mask seeds: `{list(MASK_SEEDS)}`",
        f"- Methods: `{list(METHODS)}`",
        "- No retraining, checkpoint selection, hyperparameter tuning, or test-driven mask changes are allowed.",
        "- The same atomic sample-mask cells are used for every method.",
        "- Spatial folds are descriptive; scene is the inferential cluster.",
        "",
        "This manifest was sealed before this remediation evaluator opened any new fixed-grid comparator metric.",
        "",
    ]
    _write_new(OUT / "main_comparison_fixed_grid_protocol_manifest.md", "\n".join(lines))
    print(json.dumps({"status": "SEALED", "semantic_sha256": payload["semantic_sha256"], "units": len(bundles)}, indent=2))


def validate_manifest() -> dict[str, Any]:
    payload = _read(MANIFEST)
    semantic = payload.pop("semantic_sha256", None)
    if semantic is None or _canonical(payload) != semantic:
        raise ValueError("Unified main-comparison manifest semantic hash mismatch")
    payload["semantic_sha256"] = semantic
    if payload.get("status") != "SEALED_BEFORE_UNIFIED_MAIN_COMPARISON_INFERENCE":
        raise ValueError("Unexpected unified main-comparison manifest status")
    if payload.get("protocol_id") != PROTOCOL_ID or tuple(payload.get("mask_seeds", [])) != MASK_SEEDS:
        raise ValueError("Unified main-comparison protocol definition drift")
    for section in ("source_inventory",):
        for unit in payload[section]:
            for item in unit["files"].values():
                path = resolve_asset_path(PROJECT_ROOT / item["path"])
                if _sha256(path) != item["sha256"]:
                    raise ValueError(f"Frozen source changed after seal: {path}")
    for section in ("frozen_result_sha256", "dependency_sha256"):
        for name, item in payload[section].items():
            path = resolve_asset_path(PROJECT_ROOT / item["path"])
            observed = _sha256(path)
            if section == "dependency_sha256" and name == "evaluator" and observed != item["sha256"]:
                _validate_runtime_amendment(item["sha256"], observed, semantic)
                continue
            if observed != item["sha256"]:
                raise ValueError(f"Frozen dependency changed after seal: {path}")
    return payload


def _validate_runtime_amendment(old_sha256: str, new_sha256: str, base_semantic_sha256: str) -> dict[str, Any]:
    if not AMENDMENT.is_file():
        raise ValueError("Evaluator changed after seal without a recorded runtime amendment")
    document = _read(AMENDMENT)
    semantic = document.pop("semantic_sha256", None)
    if semantic is None or _canonical(document) != semantic:
        raise ValueError("Runtime amendment semantic hash mismatch")
    document["semantic_sha256"] = semantic
    if document.get("status") != "SEALED_RUNTIME_ONLY_AMENDMENT_BEFORE_CONTROLLED_METRICS":
        raise ValueError("Unexpected runtime amendment status")
    if document.get("base_protocol_semantic_sha256") != base_semantic_sha256:
        raise ValueError("Runtime amendment references a different base protocol")
    if document.get("old_evaluator_sha256") != old_sha256:
        raise ValueError("Runtime amendment does not start from the sealed evaluator")
    if document.get("new_evaluator_sha256") == new_sha256:
        return document
    if not AMENDMENT_V2.is_file():
        raise ValueError("Evaluator changed after runtime amendment v1 without amendment v2")
    second = _read(AMENDMENT_V2)
    second_semantic = second.pop("semantic_sha256", None)
    if second_semantic is None or _canonical(second) != second_semantic:
        raise ValueError("Runtime amendment v2 semantic hash mismatch")
    second["semantic_sha256"] = second_semantic
    if second.get("status") != "SEALED_RESUME_IDENTITY_BUGFIX_BEFORE_CONTROLLED_METRICS":
        raise ValueError("Unexpected runtime amendment v2 status")
    if second.get("base_protocol_semantic_sha256") != base_semantic_sha256:
        raise ValueError("Runtime amendment v2 references a different base protocol")
    if second.get("previous_evaluator_sha256") != document.get("new_evaluator_sha256"):
        raise ValueError("Runtime amendment v2 does not continue amendment v1")
    if second.get("new_evaluator_sha256") == new_sha256:
        return second
    if not AMENDMENT_V3.is_file():
        raise ValueError("Evaluator changed after runtime amendment v2 without amendment v3")
    third = _read(AMENDMENT_V3)
    third_semantic = third.pop("semantic_sha256", None)
    if third_semantic is None or _canonical(third) != third_semantic:
        raise ValueError("Numerical-tolerance amendment v3 semantic hash mismatch")
    third["semantic_sha256"] = third_semantic
    if third.get("status") != "SEALED_NUMERICAL_REPRODUCIBILITY_TOLERANCE_AMENDMENT":
        raise ValueError("Unexpected numerical-tolerance amendment v3 status")
    if third.get("base_protocol_semantic_sha256") != base_semantic_sha256:
        raise ValueError("Numerical-tolerance amendment v3 references a different base protocol")
    if third.get("previous_evaluator_sha256") != second.get("new_evaluator_sha256"):
        raise ValueError("Numerical-tolerance amendment v3 does not continue amendment v2")
    if third.get("new_evaluator_sha256") != new_sha256:
        raise ValueError("Numerical-tolerance amendment v3 evaluator hash mismatch")
    return third


def amend_runtime() -> None:
    if AMENDMENT.exists():
        first = _read(AMENDMENT)
        current_sha = _sha256(Path(__file__).resolve())
        if first.get("new_evaluator_sha256") == current_sha:
            print(json.dumps({"status": "AMENDMENT_ALREADY_SEALED", "semantic_sha256": first.get("semantic_sha256")}, indent=2))
            return
        if AMENDMENT_V2.exists():
            second = _read(AMENDMENT_V2)
            if second.get("new_evaluator_sha256") == current_sha:
                print(json.dumps({"status": "AMENDMENT_V2_ALREADY_SEALED", "semantic_sha256": second.get("semantic_sha256")}, indent=2))
                return
            if AMENDMENT_V3.exists():
                third = _read(AMENDMENT_V3)
                print(json.dumps({"status": "AMENDMENT_V3_ALREADY_SEALED", "semantic_sha256": third.get("semantic_sha256")}, indent=2))
                return
            base = _read(MANIFEST)
            completed_conditions = []
            partial_paths = sorted((OUT / "units").glob("**/*.partial.json")) if (OUT / "units").exists() else []
            for path in partial_paths:
                state = _read(path)
                completed_conditions.extend(sorted(set(state.get("conditions", {})) - {"clean"}))
            third = {
                "status": "SEALED_NUMERICAL_REPRODUCIBILITY_TOLERANCE_AMENDMENT",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "base_protocol_id": PROTOCOL_ID,
                "base_protocol_semantic_sha256": base.get("semantic_sha256"),
                "runtime_amendment_v2_semantic_sha256": second.get("semantic_sha256"),
                "previous_evaluator_sha256": second.get("new_evaluator_sha256"),
                "new_evaluator_sha256": current_sha,
                "reason": "the fused pilot reproduced OA, AA, Macro-F1, and Kappa exactly, while cross-entropy loss differed only by floating-point accumulation order",
                "observed_maximum_absolute_difference": {
                    "oa": 0.0,
                    "aa": 0.0,
                    "macro_f1": 0.0,
                    "kappa": 0.0,
                    "loss": 7.575363270007074e-08,
                },
                "validation_tolerance": {
                    "oa": 1e-10,
                    "aa": 1e-10,
                    "macro_f1": 1e-10,
                    "kappa": 1e-10,
                    "loss": 1e-6,
                },
                "completed_controlled_conditions_when_recorded": sorted(set(completed_conditions)),
                "test_outcome_used_for_method_or_protocol_selection": False,
                "invariants": [
                    "all raw metrics remain unmodified",
                    "all checkpoints, splits, masks, methods, representations, and aggregation rules",
                    "the tolerance applies only to the B0 reproducibility assertion",
                ],
            }
            third["semantic_sha256"] = _canonical(third)
            _write_new_json(AMENDMENT_V3, third)
            _write_new(
                OUT / "main_comparison_fixed_grid_numerical_tolerance_amendment_v3.md",
                "\n".join([
                    "# Numerical reproducibility tolerance amendment",
                    "",
                    f"- Base protocol: `{PROTOCOL_ID}`",
                    f"- Amendment v3 semantic SHA-256: `{third['semantic_sha256']}`",
                    "- OA, AA, Macro-F1, and Kappa remained exactly equal in the fused pilot.",
                    "- Only the B0 reproducibility assertion for cross-entropy loss changes from 1e-10 to 1e-6; observed maximum difference was 7.6e-8.",
                    "- Raw metrics and every experimental/statistical definition remain unchanged.",
                    "",
                ]),
            )
            print(json.dumps({"status": "AMENDMENT_V3_SEALED", "semantic_sha256": third["semantic_sha256"]}, indent=2))
            return
        base = _read(MANIFEST)
        controlled_opened = []
        partial_paths = sorted((OUT / "units").glob("**/*.partial.json")) if (OUT / "units").exists() else []
        for path in partial_paths:
            state = _read(path)
            opened = sorted(set(state.get("conditions", {})) - {"clean"})
            if opened:
                controlled_opened.append({"path": _relative(path), "conditions": opened})
        if controlled_opened:
            raise ValueError(f"Controlled metrics were already opened; bug-fix amendment forbidden: {controlled_opened}")
        second = {
            "status": "SEALED_RESUME_IDENTITY_BUGFIX_BEFORE_CONTROLLED_METRICS",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "base_protocol_id": PROTOCOL_ID,
            "base_protocol_semantic_sha256": base.get("semantic_sha256"),
            "runtime_amendment_v1_semantic_sha256": first.get("semantic_sha256"),
            "previous_evaluator_sha256": first.get("new_evaluator_sha256"),
            "new_evaluator_sha256": current_sha,
            "reason": "resume identity comparison incorrectly depended on JSON key order after sort_keys serialization",
            "fix": "compare scene, fold, and model_seed explicitly by field name",
            "observed_before_amendment": {
                "new_controlled_conditions_completed": 0,
                "clean_conditions_completed": len(partial_paths),
                "test_outcome_used_for_change": False,
            },
            "invariants": [
                "all checkpoints, splits, masks, methods, representations, metrics, and aggregation rules",
                "runtime fusion and DataLoader settings sealed in amendment v1",
            ],
        }
        second["semantic_sha256"] = _canonical(second)
        _write_new_json(AMENDMENT_V2, second)
        _write_new(
            OUT / "main_comparison_fixed_grid_runtime_amendment_v2.md",
            "\n".join([
                "# Resume-identity bug-fix amendment",
                "",
                f"- Base protocol: `{PROTOCOL_ID}`",
                f"- Amendment v1 semantic SHA-256: `{first.get('semantic_sha256')}`",
                f"- Amendment v2 semantic SHA-256: `{second['semantic_sha256']}`",
                "- Recorded before any new controlled-condition metric completed.",
                "- Scope: replace order-dependent JSON dictionary comparison with explicit scene/fold/model-seed comparison.",
                "- No experimental or statistical definition changed.",
                "",
            ]),
        )
        print(json.dumps({"status": "AMENDMENT_V2_SEALED", "semantic_sha256": second["semantic_sha256"]}, indent=2))
        return
    base = _read(MANIFEST)
    base_semantic = base.get("semantic_sha256")
    old_sha = base["dependency_sha256"]["evaluator"]["sha256"]
    new_sha = _sha256(Path(__file__).resolve())
    if old_sha == new_sha:
        raise ValueError("No evaluator change exists to amend")
    controlled_opened = []
    partial_paths = sorted((OUT / "units").glob("**/*.partial.json")) if (OUT / "units").exists() else []
    for path in partial_paths:
        state = _read(path)
        opened = sorted(set(state.get("conditions", {})) - {"clean"})
        if opened:
            controlled_opened.append({"path": _relative(path), "conditions": opened})
    if controlled_opened:
        raise ValueError(f"Controlled metrics were already opened; runtime amendment forbidden: {controlled_opened}")
    document = {
        "status": "SEALED_RUNTIME_ONLY_AMENDMENT_BEFORE_CONTROLLED_METRICS",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_protocol_id": PROTOCOL_ID,
        "base_protocol_semantic_sha256": base_semantic,
        "base_protocol_file_sha256": _sha256(MANIFEST),
        "old_evaluator_sha256": old_sha,
        "new_evaluator_sha256": new_sha,
        "reason": "pilot runtime showed repeated patch extraction for zero, linear, and nearest representations; fuse those representations from one canonical patch read and use two non-persistent workers",
        "observed_before_amendment": {
            "new_controlled_conditions_completed": 0,
            "clean_conditions_completed": len(partial_paths),
            "test_outcome_used_for_change": False,
        },
        "implementation_changes": [
            "one canonical patch read now produces matched zero-fill, linear, and nearest representations for all five mask seeds",
            "DataLoader workers change from 0 to 2 and remain non-persistent",
        ],
        "invariants": [
            "all checkpoint files and hashes",
            "all split files and hashes",
            "all model definitions and weights",
            "batch size 16",
            "the five frozen mask seeds and their per-sample hash rule",
            "linear and nearest reconstruction functions",
            "all conditions, samples, metrics, and aggregation rules",
        ],
    }
    document["semantic_sha256"] = _canonical(document)
    _write_new_json(AMENDMENT, document)
    _write_new(
        OUT / "main_comparison_fixed_grid_runtime_amendment_v1.md",
        "\n".join([
            "# Runtime-only fixed-grid amendment",
            "",
            f"- Base protocol: `{PROTOCOL_ID}`",
            f"- Base semantic SHA-256: `{base_semantic}`",
            f"- Amendment semantic SHA-256: `{document['semantic_sha256']}`",
            "- Recorded after one clean pilot unit and before any new controlled-condition metric completed.",
            "- Scope: fuse duplicate patch reads and use two non-persistent data workers.",
            "- No model, checkpoint, split, mask, batch size, reconstruction rule, condition, metric, or aggregation rule changed.",
            "",
        ]),
    )
    print(json.dumps({"status": "AMENDMENT_SEALED", "semantic_sha256": document["semantic_sha256"]}, indent=2))


class _ParallelDatasets(Dataset[list[dict[str, Any]]]):
    def __init__(self, datasets: list[Dataset]) -> None:
        if not datasets or len({len(dataset) for dataset in datasets}) != 1:
            raise ValueError("Parallel datasets must be non-empty and equally sized")
        self.datasets = datasets

    def __len__(self) -> int:
        return len(self.datasets[0])

    def __getitem__(self, index: int) -> list[dict[str, Any]]:
        return [dataset[index] for dataset in self.datasets]


class _FusedConditionDataset(Dataset[list[dict[str, Any]]]):
    """Create zero, linear, and nearest representations from one patch read."""

    def __init__(self, clean: Dataset, *, corruption: str, severity: float) -> None:
        self.clean = clean
        self.corruption = corruption
        self.severity = float(severity)
        self.canonical = torch.as_tensor(clean.scene.wavelength_nm, dtype=torch.float32)
        self.mean = torch.as_tensor(clean.band_mean, dtype=torch.float32)
        self.std = torch.as_tensor(clean.band_std, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.clean)

    def __getitem__(self, index: int) -> list[dict[str, Any]]:
        canonical = dict(self.clean[index])
        wavelength = canonical["wavelength_nm"].numpy()
        count = len(wavelength)
        zero_items = []
        linear_items = []
        nearest_items = []
        for seed in MASK_SEEDS:
            key = f"{seed}|{canonical['sample_id']}|{self.corruption}|{self.severity}".encode("utf-8")
            derived = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
            rng = np.random.default_rng(derived)
            if self.corruption == "random_drop":
                keep_count = max(8, int(round(count * (1.0 - self.severity))))
                keep = np.sort(rng.choice(count, size=keep_count, replace=False))
            elif self.corruption == "contiguous_drop":
                span = float(wavelength[-1] - wavelength[0])
                drop_span = span * self.severity
                start = rng.uniform(float(wavelength[0]), float(wavelength[-1] - drop_span))
                keep = np.flatnonzero((wavelength < start) | (wavelength > start + drop_span))
                if len(keep) < 8:
                    raise ValueError("Contiguous corruption left too few bands")
            else:
                raise ValueError(f"Unsupported corruption: {self.corruption}")
            positions = torch.as_tensor(keep, dtype=torch.long)
            observed_x = canonical["x"].index_select(0, positions)
            observed_wavelength = canonical["wavelength_nm"].index_select(0, positions)

            zero = dict(canonical)
            zero["x"] = torch.zeros_like(canonical["x"])
            zero["x"].index_copy_(0, positions, observed_x)
            zero["band_valid_mask"] = torch.zeros(count, dtype=torch.bool)
            zero["band_valid_mask"].index_fill_(0, positions, True)
            zero_items.append(zero)

            observed_mask = torch.zeros(count, dtype=torch.bool)
            observed_mask.index_fill_(0, positions, True)
            for mode, destination in (("linear", linear_items), ("nearest", nearest_items)):
                item = dict(canonical)
                item["x"] = reconstruct_to_canonical_grid(
                    observed_x,
                    observed_wavelength,
                    self.canonical,
                    mode=mode,
                    band_mean=self.mean,
                    band_std=self.std,
                )
                item["wavelength_nm"] = self.canonical.clone()
                item["band_valid_mask"] = torch.ones(count, dtype=torch.bool)
                item["band_observed_mask"] = observed_mask.clone()
                destination.append(item)
        return [*zero_items, *linear_items, *nearest_items]


def _multiseed_collate(batch: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    count = len(batch[0])
    if any(len(items) != count for items in batch):
        raise ValueError("Inconsistent parallel-dataset sample")
    return [collate_hyperspectral([items[index] for items in batch]) for index in range(count)]


def _loader(dataset: Dataset, *, multiseed: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=_multiseed_collate if multiseed else collate_hyperspectral,
        pin_memory=True,
    )


def _metrics(truth: list[np.ndarray], prediction: list[np.ndarray], loss_sum: float, classes: int) -> dict[str, Any]:
    y = np.concatenate(truth)
    pred = np.concatenate(prediction)
    result = classification_metrics(y, pred, classes)
    result["loss"] = float(loss_sum / len(y))
    result["samples"] = int(len(y))
    return result


def _adapter_logits(model: torch.nn.Module, x: torch.Tensor, mask: torch.Tensor, wavelength: torch.Tensor) -> torch.Tensor:
    return model(x, mask, wavelength, return_diagnostics=True)[0]


def _base_logits(model: torch.nn.Module, x: torch.Tensor, _mask: torch.Tensor, _wavelength: torch.Tensor) -> torch.Tensor:
    return model(x)


def _load_models(bundle: dict[str, Any], clean: Dataset, device: torch.device) -> dict[str, tuple[torch.nn.Module, Callable[..., torch.Tensor]]]:
    rep = bundle["replication_source"]
    final = bundle["final_source"]
    soft_source = bundle["soft_source"]
    classifier_source = bundle["classifier_source"]
    classes = int(rep["data"]["num_classes"])
    bands = int(clean[0]["x"].shape[0])
    split_sha = str(rep["split_sha256"])

    b0, b0_payload = load_legacy_checkpoint(
        rep["clean_checkpoint"], in_features=bands, hidden_dim=64, num_classes=classes,
        expected_split_sha256=split_sha, device=device,
    )
    b1, b1_payload = load_legacy_checkpoint(
        rep["mixed_checkpoint"], in_features=bands, hidden_dim=64, num_classes=classes,
        expected_split_sha256=split_sha, device=device,
    )
    classifier, classifier_payload = load_legacy_checkpoint(
        classifier_source["checkpoint"], in_features=bands, hidden_dim=64, num_classes=classes,
        expected_split_sha256=split_sha, device=device,
    )
    if int(b0_payload.get("step", -1)) != 4800 or int(b1_payload.get("step", -1)) != 4800:
        raise ValueError("B0/B1 checkpoint step mismatch")
    if classifier_payload.get("method") != "classifier_only_from_frozen_B0" or int(classifier_payload.get("step", -1)) != 4800:
        raise ValueError("Classifier-only checkpoint metadata mismatch")

    ordinary_backbone, _ = load_legacy_checkpoint(
        rep["clean_checkpoint"], in_features=bands, hidden_dim=64, num_classes=classes,
        expected_split_sha256=split_sha, device=device,
    )
    ordinary = OrdinaryConditionalAdapter(
        ordinary_backbone, feature_dim=64, bottleneck_dim=16, include_wavelength=False,
    ).to(device)
    ordinary_payload = torch.load(final_eval._center_ordinary_checkpoint(final), map_location="cpu")
    if ordinary_payload.get("split_sha256") != split_sha or int(ordinary_payload.get("step", -1)) != 4800:
        raise ValueError("Ordinary-adapter checkpoint metadata mismatch")
    ordinary.load_state_dict(ordinary_payload["model"], strict=True)

    redundant_base, soft = soft_eval._load_models(soft_source, clean, device)
    del redundant_base
    models = {
        "b0": (b0, _base_logits),
        "b1_full_mixed": (b1, _base_logits),
        "classifier_only": (classifier, _base_logits),
        "ordinary_adapter": (ordinary, _adapter_logits),
        "soft_preservation": (soft, _adapter_logits),
    }
    for model, _ in models.values():
        model.eval()
    return models


@torch.inference_mode()
def _evaluate_clean(
    models: dict[str, tuple[torch.nn.Module, Callable[..., torch.Tensor]]],
    dataset: Dataset,
    device: torch.device,
    classes: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    names = list(models)
    truth: list[np.ndarray] = []
    predictions = {name: [] for name in names}
    losses = {name: 0.0 for name in names}
    mismatch = {name: 0 for name in names if name != "b0"}
    maximum = {name: 0.0 for name in names if name != "b0"}
    diff_sum = {name: 0.0 for name in names if name != "b0"}
    total = 0
    for batch in _loader(dataset, multiseed=False):
        x, wavelength, mask, y = move_view(batch, device)
        logits = {name: forward(model, x, mask, wavelength) for name, (model, forward) in models.items()}
        if any(not torch.isfinite(value).all() for value in logits.values()):
            raise FloatingPointError("Non-finite clean logits")
        truth.append(y.cpu().numpy())
        total += int(y.numel())
        for name, value in logits.items():
            predictions[name].append(value.argmax(-1).cpu().numpy())
            losses[name] += float(torch.nn.functional.cross_entropy(value, y, reduction="sum"))
            if name != "b0":
                difference = (value - logits["b0"]).abs()
                mismatch[name] += int((value.argmax(-1) != logits["b0"].argmax(-1)).sum())
                maximum[name] = max(maximum[name], float(difference.max()))
                diff_sum[name] += float(difference.sum())
    metrics = {name: _metrics(truth, predictions[name], losses[name], classes) for name in names}
    audits = {
        name: {
            "samples": total,
            "prediction_mismatches": mismatch[name],
            "prediction_mismatch_rate": mismatch[name] / total,
            "max_clean_logit_difference": maximum[name],
            "mean_clean_logit_difference": diff_sum[name] / (total * classes),
            "exact_equivalence": mismatch[name] == 0 and maximum[name] == 0.0,
        }
        for name in mismatch
    }
    for name in ("linear_interpolation", "nearest_interpolation"):
        metrics[name] = json.loads(json.dumps(metrics["b0"]))
        audits[name] = {
            "samples": total,
            "prediction_mismatches": 0,
            "prediction_mismatch_rate": 0.0,
            "max_clean_logit_difference": 0.0,
            "mean_clean_logit_difference": 0.0,
            "exact_equivalence": True,
        }
    return metrics, audits


@torch.inference_mode()
def _evaluate_multiseed(
    models: dict[str, tuple[torch.nn.Module, Callable[..., torch.Tensor]]],
    dataset: Dataset,
    device: torch.device,
    classes: int,
) -> dict[int, dict[str, dict[str, Any]]]:
    names = list(models)
    truth = {seed: [] for seed in MASK_SEEDS}
    predictions = {seed: {name: [] for name in names} for seed in MASK_SEEDS}
    losses = {seed: {name: 0.0 for name in names} for seed in MASK_SEEDS}
    for batches in _loader(dataset, multiseed=True):
        sizes = [int(batch["y"].numel()) for batch in batches]
        if len(batches) != len(MASK_SEEDS) or len(set(sizes)) != 1:
            raise ValueError("Unexpected fixed-mask batch structure")
        x = torch.cat([batch["x"] for batch in batches]).to(device, non_blocking=True)
        wavelength = torch.cat([batch["wavelength_nm"] for batch in batches]).to(device, non_blocking=True)
        mask = torch.cat([batch["band_valid_mask"] for batch in batches]).to(device, non_blocking=True)
        y = torch.cat([batch["y"] for batch in batches]).to(device, non_blocking=True)
        outputs = {name: forward(model, x, mask, wavelength) for name, (model, forward) in models.items()}
        if any(not torch.isfinite(value).all() for value in outputs.values()):
            raise FloatingPointError("Non-finite corrupted-input logits")
        offset = 0
        for seed, size in zip(MASK_SEEDS, sizes):
            sl = slice(offset, offset + size)
            target = y[sl]
            truth[seed].append(target.cpu().numpy())
            for name, value in outputs.items():
                logits = value[sl]
                predictions[seed][name].append(logits.argmax(-1).cpu().numpy())
                losses[seed][name] += float(torch.nn.functional.cross_entropy(logits, target, reduction="sum"))
            offset += size
    return {
        seed: {name: _metrics(truth[seed], predictions[seed][name], losses[seed][name], classes) for name in names}
        for seed in MASK_SEEDS
    }


@torch.inference_mode()
def _evaluate_fused_condition(
    models: dict[str, tuple[torch.nn.Module, Callable[..., torch.Tensor]]],
    dataset: Dataset,
    device: torch.device,
    classes: int,
) -> tuple[dict[int, dict[str, dict[str, Any]]], dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    zero_names = list(models)
    truth = {seed: [] for seed in MASK_SEEDS}
    zero_predictions = {seed: {name: [] for name in zero_names} for seed in MASK_SEEDS}
    zero_losses = {seed: {name: 0.0 for name in zero_names} for seed in MASK_SEEDS}
    linear_predictions = {seed: [] for seed in MASK_SEEDS}
    nearest_predictions = {seed: [] for seed in MASK_SEEDS}
    linear_losses = {seed: 0.0 for seed in MASK_SEEDS}
    nearest_losses = {seed: 0.0 for seed in MASK_SEEDS}

    for batches in _loader(dataset, multiseed=True):
        if len(batches) != 3 * len(MASK_SEEDS):
            raise ValueError("Unexpected fused-condition batch structure")
        groups = [batches[index * len(MASK_SEEDS):(index + 1) * len(MASK_SEEDS)] for index in range(3)]
        sizes = [int(batch["y"].numel()) for batch in groups[0]]
        if len(set(sizes)) != 1:
            raise ValueError("Inconsistent fused-condition batch sizes")

        def joined(items: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            return (
                torch.cat([item["x"] for item in items]).to(device, non_blocking=True),
                torch.cat([item["wavelength_nm"] for item in items]).to(device, non_blocking=True),
                torch.cat([item["band_valid_mask"] for item in items]).to(device, non_blocking=True),
                torch.cat([item["y"] for item in items]).to(device, non_blocking=True),
            )

        zero_x, zero_wavelength, zero_mask, zero_y = joined(groups[0])
        linear_x, linear_wavelength, linear_mask, _ = joined(groups[1])
        nearest_x, nearest_wavelength, nearest_mask, _ = joined(groups[2])
        outputs = {
            name: forward(model, zero_x, zero_mask, zero_wavelength)
            for name, (model, forward) in models.items()
        }
        b0_model, b0_forward = models["b0"]
        linear_logits = b0_forward(b0_model, linear_x, linear_mask, linear_wavelength)
        nearest_logits = b0_forward(b0_model, nearest_x, nearest_mask, nearest_wavelength)
        if any(not value.isfinite().all() for value in (*outputs.values(), linear_logits, nearest_logits)):
            raise FloatingPointError("Non-finite fused-condition logits")

        offset = 0
        for seed, size in zip(MASK_SEEDS, sizes):
            sl = slice(offset, offset + size)
            target = zero_y[sl]
            truth[seed].append(target.cpu().numpy())
            for name, value in outputs.items():
                logits = value[sl]
                zero_predictions[seed][name].append(logits.argmax(-1).cpu().numpy())
                zero_losses[seed][name] += float(torch.nn.functional.cross_entropy(logits, target, reduction="sum"))
            for value, predictions, losses in (
                (linear_logits, linear_predictions, linear_losses),
                (nearest_logits, nearest_predictions, nearest_losses),
            ):
                logits = value[sl]
                predictions[seed].append(logits.argmax(-1).cpu().numpy())
                losses[seed] += float(torch.nn.functional.cross_entropy(logits, target, reduction="sum"))
            offset += size

    zero_results = {
        seed: {
            name: _metrics(truth[seed], zero_predictions[seed][name], zero_losses[seed][name], classes)
            for name in zero_names
        }
        for seed in MASK_SEEDS
    }
    linear_results = {
        seed: _metrics(truth[seed], linear_predictions[seed], linear_losses[seed], classes)
        for seed in MASK_SEEDS
    }
    nearest_results = {
        seed: _metrics(truth[seed], nearest_predictions[seed], nearest_losses[seed], classes)
        for seed in MASK_SEEDS
    }
    return zero_results, linear_results, nearest_results


def _imputation_dataset(clean: Dataset, *, mode: str, corruption: str, severity: float) -> Dataset:
    canonical = torch.as_tensor(clean.scene.wavelength_nm)
    mean = torch.as_tensor(clean.band_mean)
    std = torch.as_tensor(clean.band_std)
    datasets = [
        DeterministicImputationDataset(
            clean,
            canonical_wavelength_nm=canonical,
            band_mean=mean,
            band_std=std,
            corruption=corruption,
            severity=severity,
            seed=seed,
            mode=mode,
        )
        for seed in MASK_SEEDS
    ]
    return _ParallelDatasets(datasets)


def _record(
    key: dict[str, Any], method: str, condition: str, family: str, mask_seed: int | None, metrics: dict[str, Any]
) -> dict[str, Any]:
    return {
        **key,
        "model": method,
        "condition": condition,
        "family": family,
        "domain": "clean" if condition == "clean" else "controlled",
        "mask_seed": mask_seed,
        "metrics": metrics,
    }


def _bundle_map() -> dict[tuple[str, int, int], dict[str, Any]]:
    return {_source_key(item["replication_source"]): item for item in _build_sources()}


def _unit_paths(key: tuple[str, int, int]) -> tuple[Path, Path]:
    root = OUT / "units" / key[0] / f"fold_{key[1]}" / f"model_seed_{key[2]}"
    return root.with_suffix(".json"), root.with_suffix(".partial.json")


def _evaluate_unit(bundle: dict[str, Any], protocol_hash: str, device: torch.device) -> None:
    key_tuple = _source_key(bundle["replication_source"])
    final_path, partial_path = _unit_paths(key_tuple)
    if final_path.exists():
        document = _read(final_path)
        if document.get("status") != "COMPLETE" or document.get("protocol_semantic_sha256") != protocol_hash:
            raise ValueError(f"Invalid completed unit: {final_path}")
        print(json.dumps({"event": "unit_skip", "key": key_tuple}), flush=True)
        return
    rep = bundle["replication_source"]
    zero, _, _ = replication.make_test_datasets(rep)
    clean = zero["clean"]
    classes = int(rep["data"]["num_classes"])
    seed_everything(key_tuple[2])
    models = _load_models(bundle, clean, device)
    if partial_path.exists():
        state = _read(partial_path)
        state_key = _unit_key(state["key"]["scene"], state["key"]["fold"], state["key"]["model_seed"])
        if state.get("protocol_semantic_sha256") != protocol_hash or state_key != key_tuple:
            raise ValueError(f"Partial-state identity mismatch: {partial_path}")
    else:
        state = {
            "protocol_semantic_sha256": protocol_hash,
            "key": {"scene": key_tuple[0], "fold": key_tuple[1], "model_seed": key_tuple[2]},
            "conditions": {},
            "clean_audit": {},
        }
        _write_state(partial_path, state)

    if "clean" not in state["conditions"]:
        clean_metrics, audits = _evaluate_clean(models, clean, device, classes)
        state["conditions"]["clean"] = {
            "records": [
                _record(state["key"], method, "clean", "clean", None, clean_metrics[method])
                for method in EVALUATED_METHODS
            ],
            "b0_validation": _record(state["key"], "b0", "clean", "clean", None, clean_metrics["b0"]),
        }
        state["clean_audit"] = audits
        _write_state(partial_path, state)
        print(json.dumps({"event": "condition_complete", "key": key_tuple, "condition": "clean"}), flush=True)

    zero_models = {name: models[name] for name in ("b0", "b1_full_mixed", "classifier_only", "ordinary_adapter", "soft_preservation")}
    b0_only = {"b0": models["b0"]}
    for condition, (corruption, severity, family) in CONDITIONS.items():
        if condition in state["conditions"]:
            continue
        zero_results, linear_results, nearest_results = _evaluate_fused_condition(
            zero_models,
            _FusedConditionDataset(clean, corruption=corruption, severity=severity),
            device,
            classes,
        )
        records = []
        validation = []
        for mask_seed in MASK_SEEDS:
            validation.append(_record(state["key"], "b0", condition, family, mask_seed, zero_results[mask_seed]["b0"]))
            for method in ("b1_full_mixed", "classifier_only", "ordinary_adapter", "soft_preservation"):
                records.append(_record(state["key"], method, condition, family, mask_seed, zero_results[mask_seed][method]))
            records.append(_record(state["key"], "linear_interpolation", condition, family, mask_seed, linear_results[mask_seed]))
            records.append(_record(state["key"], "nearest_interpolation", condition, family, mask_seed, nearest_results[mask_seed]))
        state["conditions"][condition] = {"records": records, "b0_validation": validation}
        _write_state(partial_path, state)
        print(json.dumps({"event": "condition_complete", "key": key_tuple, "condition": condition}), flush=True)

    required = {"clean", *CONDITIONS}
    if set(state["conditions"]) != required:
        raise RuntimeError(f"Incomplete unit state: {key_tuple}")
    records = []
    validation = []
    for condition in ("clean", *CONDITIONS):
        records.extend(state["conditions"][condition]["records"])
        item = state["conditions"][condition]["b0_validation"]
        validation.extend(item if isinstance(item, list) else [item])
    completed = {
        "status": "COMPLETE",
        "protocol_semantic_sha256": protocol_hash,
        "key": state["key"],
        "split_sha256": bundle["replication_source"]["split_sha256"],
        "clean_audit": state["clean_audit"],
        "records": records,
        "b0_validation": validation,
    }
    _write_new_json(final_path, completed)
    print(json.dumps({"event": "unit_complete", "key": key_tuple, "records": len(records)}), flush=True)
    del models
    torch.cuda.empty_cache()


def evaluate(shard_index: int, num_shards: int, max_units: int | None) -> None:
    manifest = validate_manifest()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError("Invalid shard selection")
    bundles = [bundle for index, bundle in enumerate(_build_sources()) if index % num_shards == shard_index]
    if max_units is not None:
        bundles = bundles[:max_units]
    device = torch.device("cuda")
    for index, bundle in enumerate(bundles, start=1):
        print(json.dumps({"event": "unit_start", "index": index, "total": len(bundles), "key": _source_key(bundle["replication_source"])}), flush=True)
        _evaluate_unit(bundle, manifest["semantic_sha256"], device)


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _as_number(value: Any) -> Any:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return value
    text = str(value)
    if text.lower() in {"true", "false"}:
        return text.lower() == "true"
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return value


def _flatten_record(record: dict[str, Any]) -> dict[str, Any]:
    metrics = record["metrics"]
    return {
        "backbone": "CenterMamba",
        "condition": record["condition"],
        "domain": record["domain"],
        "family": record["family"],
        "fold": int(record["fold"]),
        "mask_seed": record["mask_seed"],
        "model": record["model"],
        "model_seed": int(record["model_seed"]),
        "scene": record["scene"],
        **{name: metrics[name] for name in METRIC_NAMES},
        "samples": metrics["samples"],
    }


def _read_reused_rows() -> list[dict[str, Any]]:
    paths = _frozen_result_paths()
    rows = []
    for row in _csv_rows(paths["fixed_grid_raw"]):
        if row["backbone"] == "CenterMamba" and row["domain"] in {"clean", "controlled"} and row["model"] in {"b0", "cma"}:
            rows.append({key: _as_number(value) for key, value in row.items() if key != "actual_missing_ratio"})
    for row in _csv_rows(paths["hiil_raw"]):
        if row["domain"] in {"clean", "controlled"}:
            rows.append({key: _as_number(value) for key, value in row.items() if key != "hiil_valid_output_fraction_mean"})
    return rows


def _row_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["scene"], int(row["fold"]), int(row["model_seed"]), row["condition"],
        None if row.get("mask_seed") in (None, "") else int(row["mask_seed"]), row["model"],
    )


def _validate_b0(rows: list[dict[str, Any]], validations: list[dict[str, Any]]) -> None:
    reference = {_row_key(row): row for row in rows if row["model"] == "b0"}
    if len(reference) != 837 or len(validations) != 837:
        raise ValueError(f"Unexpected B0 validation matrix: reference={len(reference)}, validation={len(validations)}")
    for row in validations:
        key = _row_key(row)
        other = reference.get(key)
        if other is None:
            raise ValueError(f"No reused B0 row for {key}")
        for metric in METRIC_NAMES:
            tolerance = 1e-6 if metric == "loss" else 1e-10
            if abs(float(row[metric]) - float(other[metric])) > tolerance:
                raise ValueError(f"B0 re-evaluation drift for {key}/{metric}: {row[metric]} vs {other[metric]}")


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _bootstrap_scene(values: list[float], seed: int) -> tuple[float, float, float]:
    if len(values) != 3:
        raise ValueError("Scene-cluster inference requires exactly three scene effects")
    rng = np.random.default_rng(seed)
    data = np.asarray(values, dtype=np.float64)
    draws = data[rng.integers(0, len(data), size=(BOOTSTRAP_RESAMPLES, len(data)))].mean(axis=1)
    return float(data.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def _aggregate_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    fold_rows = []
    for family in ("seen", "unseen_severity"):
        for scene in ("hanchuan", "honghu", "salinas"):
            for fold in (1, 2, 3):
                for method in METHODS:
                    items = [row for row in rows if row["family"] == family and row["scene"] == scene and int(row["fold"]) == fold and row["model"] == method]
                    expected = 30 if family == "seen" else 60
                    if len(items) != expected:
                        raise ValueError(f"Incomplete fold grid for {family}/{scene}/{fold}/{method}: {len(items)} vs {expected}")
                    base = [row for row in rows if row["family"] == family and row["scene"] == scene and int(row["fold"]) == fold and row["model"] == "b0"]
                    fold_rows.append({
                        "family": family,
                        "scene": scene,
                        "fold": fold,
                        "model": method,
                        **{name: statistics.mean(float(item[name]) for item in items) for name in METRIC_NAMES},
                        "delta_oa_vs_b0": statistics.mean(float(item["oa"]) for item in items) - statistics.mean(float(item["oa"]) for item in base),
                    })
    scene_rows = []
    for family in ("seen", "unseen_severity"):
        for scene in ("hanchuan", "honghu", "salinas"):
            for method in METHODS:
                items = [row for row in fold_rows if row["family"] == family and row["scene"] == scene and row["model"] == method]
                scene_rows.append({
                    "family": family,
                    "scene": scene,
                    "model": method,
                    **{name: statistics.mean(float(item[name]) for item in items) for name in METRIC_NAMES},
                    "delta_oa_vs_b0": statistics.mean(float(item["delta_oa_vs_b0"]) for item in items),
                })
    summary = []
    for family_index, family in enumerate(("seen", "unseen_severity")):
        for method_index, method in enumerate(METHODS):
            scenes = [row for row in scene_rows if row["family"] == family and row["model"] == method]
            folds = [row for row in fold_rows if row["family"] == family and row["model"] == method]
            effects = [float(row["delta_oa_vs_b0"]) for row in scenes]
            mean, low, high = _bootstrap_scene(effects, BOOTSTRAP_SEED + family_index * 100 + method_index)
            summary.append({
                "family": family,
                "model": method,
                "oa": statistics.mean(float(row["oa"]) for row in scenes),
                "delta_oa_vs_b0": mean,
                "delta_oa_ci95_low": low,
                "delta_oa_ci95_high": high,
                "positive_scenes": sum(value > 0 for value in effects),
                "positive_folds_descriptive": sum(float(row["delta_oa_vs_b0"]) > 0 for row in folds),
            })
    return fold_rows, scene_rows, summary


def _clean_audits(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for unit in units:
        key = unit["key"]
        for method, audit in unit["clean_audit"].items():
            rows.append({**key, "model": method, **audit})
        rows.append({
            **key, "model": "b0", "samples": unit["clean_audit"]["b1_full_mixed"]["samples"],
            "prediction_mismatches": 0, "prediction_mismatch_rate": 0.0,
            "max_clean_logit_difference": 0.0, "mean_clean_logit_difference": 0.0,
            "exact_equivalence": True,
        })
    fixed_rows = _csv_rows(_frozen_result_paths()["fixed_grid_clean_audit"])
    for item in fixed_rows:
        rows.append({
            "scene": item["scene"], "fold": int(item["fold"]), "model_seed": int(item["model_seed"]), "model": "cma",
            "samples": int(item["samples"]), "prediction_mismatches": int(item["prediction_mismatches"]),
            "prediction_mismatch_rate": float(item["prediction_mismatch_rate"]),
            "max_clean_logit_difference": float(item["max_clean_logit_difference"]),
            "mean_clean_logit_difference": float(item["mean_clean_logit_difference"]),
            "exact_equivalence": item["exact_equivalence"].lower() == "true",
        })
    hiil_rows = _csv_rows(_frozen_result_paths()["hiil_clean_audit"])
    for item in hiil_rows:
        rows.append({
            "scene": item["scene"], "fold": int(item["fold"]), "model_seed": int(item["model_seed"]), "model": "hiil",
            "samples": int(item["samples"]), "prediction_mismatches": int(item["prediction_mismatches"]),
            "prediction_mismatch_rate": float(item["prediction_mismatch_rate"]),
            "max_clean_logit_difference": None, "mean_clean_logit_difference": None,
            "exact_equivalence": item["exact_clean_equivalence"].lower() == "true",
        })
    for method in METHODS:
        count = sum(row["model"] == method for row in rows)
        if count != 27:
            raise ValueError(f"Expected 27 clean audits for {method}, found {count}")
    return rows


def _clean_summary(rows: list[dict[str, Any]], audits: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {}
    for method in METHODS:
        clean_rows = [row for row in rows if row["family"] == "clean" and row["model"] == method]
        method_audits = [row for row in audits if row["model"] == method]
        scene_oa = []
        for scene in ("hanchuan", "honghu", "salinas"):
            scene_oa.append(statistics.mean(float(row["oa"]) for row in clean_rows if row["scene"] == scene))
        mismatches = sum(int(row["prediction_mismatches"]) for row in method_audits)
        samples = sum(int(row["samples"]) for row in method_audits)
        result[method] = {
            "clean_oa": statistics.mean(scene_oa),
            "prediction_mismatch_rate": mismatches / samples,
            "prediction_mismatches": mismatches,
            "samples": samples,
            "exact_units": sum(bool(row["exact_equivalence"]) for row in method_audits),
        }
    return result


def aggregate() -> None:
    manifest = validate_manifest()
    unit_paths = sorted((OUT / "units").glob("**/model_seed_*.json"))
    unit_paths = [path for path in unit_paths if not path.name.endswith(".partial.json")]
    if len(unit_paths) != 27:
        raise ValueError(f"Expected 27 completed units, found {len(unit_paths)}")
    units = [_read(path) for path in unit_paths]
    if any(unit.get("status") != "COMPLETE" or unit.get("protocol_semantic_sha256") != manifest["semantic_sha256"] for unit in units):
        raise ValueError("Completed unit status/protocol mismatch")

    reused = _read_reused_rows()
    new_rows = [_flatten_record(record) for unit in units for record in unit["records"]]
    validations = [_flatten_record(record) for unit in units for record in unit["b0_validation"]]
    _validate_b0(reused, validations)
    rows = reused + new_rows
    keys = [_row_key(row) for row in rows]
    if len(rows) != 7533 or len(set(keys)) != len(keys):
        raise ValueError(f"Unified raw grid is incomplete or duplicated: rows={len(rows)}, unique={len(set(keys))}")
    method_counts = {method: sum(row["model"] == method for row in rows) for method in METHODS}
    if any(count != 837 for count in method_counts.values()):
        raise ValueError(f"Method grid counts differ: {method_counts}")

    audits = _clean_audits(units)
    fold_rows, scene_rows, summary_rows = _aggregate_rows(rows)
    clean = _clean_summary(rows, audits)
    for row in summary_rows:
        row.update(clean[row["model"]])

    raw_fields = ["backbone", "condition", "domain", "family", "fold", "mask_seed", "model", "model_seed", "scene", *METRIC_NAMES, "samples"]
    audit_fields = ["scene", "fold", "model_seed", "model", "samples", "prediction_mismatches", "prediction_mismatch_rate", "max_clean_logit_difference", "mean_clean_logit_difference", "exact_equivalence"]
    _write_csv(OUT / "main_comparison_metrics_raw.csv", sorted(rows, key=_row_key), raw_fields)
    _write_csv(OUT / "main_comparison_b0_reproducibility_check.csv", sorted(validations, key=_row_key), raw_fields)
    _write_csv(OUT / "main_comparison_clean_audit.csv", sorted(audits, key=lambda row: (row["model"], row["scene"], row["fold"], row["model_seed"])), audit_fields)
    _write_csv(OUT / "main_comparison_fold_summary.csv", fold_rows)
    _write_csv(OUT / "main_comparison_scene_summary.csv", scene_rows)
    _write_csv(OUT / "main_comparison_summary.csv", summary_rows)

    indexed = {(row["model"], row["family"]): row for row in summary_rows}
    lines = [
        "# Unified JPRS main comparison — fixed-grid results",
        "",
        f"Protocol: `{PROTOCOL_ID}`  ",
        f"Semantic SHA-256: `{manifest['semantic_sha256']}`",
        "",
        "All methods below use the same scenes, spatial folds, test centers, initialization identifiers, conditions, samples, and five fixed mask realizations.",
        "",
        "| Method | Clean mismatch (%) | Exact clean units | Seen ΔOA (pp) | Seen 95% scene CI | Unseen-severity ΔOA (pp) | Unseen 95% scene CI |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHOD_LABELS:
        seen = indexed[(method, "seen")]
        unseen = indexed[(method, "unseen_severity")]
        lines.append(
            f"| {METHOD_LABELS[method]} | {100*seen['prediction_mismatch_rate']:.2f} | {seen['exact_units']}/27 | "
            f"{100*seen['delta_oa_vs_b0']:+.2f} | [{100*seen['delta_oa_ci95_low']:+.2f}, {100*seen['delta_oa_ci95_high']:+.2f}] | "
            f"{100*unseen['delta_oa_vs_b0']:+.2f} | [{100*unseen['delta_oa_ci95_low']:+.2f}, {100*unseen['delta_oa_ci95_high']:+.2f}] |"
        )
    lines.extend([
        "",
        "## Interpretation boundary",
        "",
        "- This table closes the controlled main-comparison grid mismatch; it does not create real-sensor missing-band evidence.",
        "- CMA is interpreted as a constrained clean-safe operating point. The hard gate is necessary for its exact clean-function identity, not necessarily for maximizing corrupted-input OA.",
        "- Folds are descriptive because their test centers overlap. Confidence intervals use the three scenes as paired clusters.",
        "",
    ])
    _write_new(OUT / "main_comparison_summary.md", "\n".join(lines))
    _write_new_json(OUT / "evaluation_complete.json", {
        "status": "COMPLETE",
        "protocol_id": PROTOCOL_ID,
        "protocol_semantic_sha256": manifest["semantic_sha256"],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "methods": list(METHODS),
        "raw_rows": len(rows),
        "units": len(units),
        "b0_reproducibility_check": "PASS",
        "test_metrics_opened_by_this_protocol": True,
    })
    print(json.dumps({"status": "COMPLETE", "rows": len(rows), "methods": method_counts}, indent=2))


def preflight() -> None:
    bundles = _build_sources()
    payload = _manifest_payload(bundles)
    print(json.dumps({
        "status": "PASS_TEST_NOT_OPENED",
        "protocol_id": PROTOCOL_ID,
        "units": len(bundles),
        "methods": list(METHODS),
        "mask_seeds": list(MASK_SEEDS),
        "candidate_semantic_sha256": _canonical(payload),
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--preflight", action="store_true")
    actions.add_argument("--seal", action="store_true")
    actions.add_argument("--evaluate", action="store_true")
    actions.add_argument("--aggregate", action="store_true")
    actions.add_argument("--amend-runtime", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-units", type=int)
    args = parser.parse_args()
    if args.preflight:
        preflight()
    elif args.seal:
        seal()
    elif args.evaluate:
        evaluate(args.shard_index, args.num_shards, args.max_units)
    elif args.amend_runtime:
        amend_runtime()
    else:
        aggregate()


if __name__ == "__main__":
    main()
