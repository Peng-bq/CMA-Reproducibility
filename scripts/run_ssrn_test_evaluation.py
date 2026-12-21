"""Seal, execute, and aggregate the one-time SSRN B0/CMA-v1 test evaluation.

The ``seal`` phase only verifies already-frozen training artifacts and records
hashes. It never opens a split, scene, dataset, test coordinate, test label, or
model prediction. The ``evaluate`` phase is the first phase permitted to read
test coordinates. The ``aggregate`` phase treats a spatial fold, after averaging
the three initialization seeds, as the independent paired inference unit.
"""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import random
import statistics
import sys
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml


PROJECT_ROOT = workspace_root()
sys.path.insert(0, str(resolve_asset_path(PROJECT_ROOT / "src")))

from lambda_mamba.data.corruptions import FixedGridSpectralCorruptionDataset  # noqa: E402
from lambda_mamba.data.envi_dataset import (  # noqa: E402
    EnviScene,
    HyperspectralPatchDataset,
    collate_hyperspectral,
    compute_band_statistics,
)
from lambda_mamba.models.conditional_missingness_adapter import ConditionalMissingnessAdapter  # noqa: E402
from lambda_mamba.models.ssrn_adapter import SSRN8Adapter  # noqa: E402


PROTOCOL = "ssrn_cross_backbone_test_evaluation_v1"
TRAINING_PROTOCOL = "ssrn_cross_backbone_formal_v1"
SCENES = ("hanchuan", "honghu", "salinas")
FOLDS = (1, 2, 3)
INIT_SEEDS = (20260911, 20260912, 20260913)
PATCH_SIZE = 7
B0_STEP = 2400
CMA_STEP = 400
FEATURE_DIM = 24
BOTTLENECK_DIM = 16
TRAINABLE_CMA_PARAMETERS = 1097
BOOTSTRAP_SAMPLES = 100_000
BOOTSTRAP_SEED = 20260920
SCENE_CONFIGS = {
    "hanchuan": "configs/dataset/whu_hi_hanchuan.yaml",
    "honghu": "configs/dataset/whu_hi_honghu.yaml",
    "salinas": "configs/dataset/salinas_aviris.yaml",
}
CONDITIONS = [
    {"name": "clean", "group": "clean", "type": None, "severity": None},
    {"name": "random_drop_30", "group": "seen", "type": "random_drop", "severity": 0.30},
    {"name": "contiguous_drop_20", "group": "seen", "type": "contiguous_drop", "severity": 0.20},
    {"name": "random_drop_10", "group": "unseen_severity", "type": "random_drop", "severity": 0.10},
    {"name": "random_drop_50", "group": "unseen_severity", "type": "random_drop", "severity": 0.50},
    {"name": "contiguous_drop_10", "group": "unseen_severity", "type": "contiguous_drop", "severity": 0.10},
    {"name": "contiguous_drop_30", "group": "unseen_severity", "type": "contiguous_drop", "severity": 0.30},
]
CONDITION_NAMES = tuple(item["name"] for item in CONDITIONS)
METRIC_NAMES = ("oa", "aa", "macro_f1", "kappa")
ENDPOINT_NAMES = ("clean", "seen_mean", "unseen_severity_mean")
FROZEN_TRAINING_PATH = resolve_asset_path("reports/cross_backbone/ssrn_training_frozen_manifest_v1.json")
TEST_MANIFEST_PATH = resolve_asset_path("reports/cross_backbone/ssrn_test_evaluation_manifest_v1.json")
RUN_ROOT = resolve_asset_path("runs/cross_backbone/ssrn_test_evaluation_v1")
REPORT_DIR = resolve_asset_path("reports/cross_backbone/ssrn_test_evaluation_v1")
SOURCE_PATHS = {
    "evaluator_and_aggregator": "scripts/run_ssrn_test_evaluation.py",
    "ssrn_translation": "src/lambda_mamba/models/ssrn_adapter.py",
    "conditional_adapter": "src/lambda_mamba/models/conditional_missingness_adapter.py",
    "dataset": "src/lambda_mamba/data/envi_dataset.py",
    "corruptions": "src/lambda_mamba/data/corruptions.py",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_hash(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json_new(path: Path, payload: dict[str, Any]) -> None:
    _write_text_new(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _write_text_new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite sealed/formal artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _verify_canonical_manifest(document: dict[str, Any], *, label: str) -> str:
    payload = dict(document)
    expected = payload.pop("manifest_sha256", None)
    if not isinstance(expected, str) or _canonical_hash(payload) != expected:
        raise ValueError(f"{label} canonical manifest hash mismatch")
    return expected


def _record_key(record: dict[str, Any]) -> tuple[str, int, int]:
    return (
        str(record["scene_key"]),
        int(record["fold"]),
        int(record["initialization_seed"]),
    )


def _expected_keys() -> set[tuple[str, int, int]]:
    return {(scene, fold, seed) for scene in SCENES for fold in FOLDS for seed in INIT_SEEDS}


def seal_test_protocol() -> None:
    target = resolve_asset_path(PROJECT_ROOT / TEST_MANIFEST_PATH)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite sealed test manifest: {target}")
    frozen_path = resolve_asset_path(PROJECT_ROOT / FROZEN_TRAINING_PATH)
    frozen = _read_json(frozen_path)
    frozen_manifest_hash = _verify_canonical_manifest(frozen, label="Frozen training")
    if frozen.get("protocol") != TRAINING_PROTOCOL:
        raise ValueError("Unexpected frozen training protocol")
    if frozen.get("status") != "FROZEN_AFTER_VALIDATION_ONLY_TRAINING":
        raise ValueError("SSRN training is not formally frozen")
    if any(frozen.get(name) is not False for name in (
        "test_coordinates_materialized", "test_metrics_computed", "test_data_accessed"
    )):
        raise ValueError("Frozen training manifest indicates prior test access")
    if frozen.get("test_conditions") != CONDITIONS:
        raise ValueError("Frozen test conditions differ from the preregistered matrix")

    formal = frozen.get("formal_protocol", {})
    formal_path = resolve_asset_path(PROJECT_ROOT / str(formal.get("path")))
    if _sha256(formal_path) != formal.get("sha256"):
        raise ValueError("Formal training protocol file changed after training freeze")
    formal_document = _read_json(formal_path)
    if _verify_canonical_manifest(formal_document, label="Formal training") != formal.get("manifest_sha256"):
        raise ValueError("Frozen formal protocol identity mismatch")

    indexed: dict[tuple[str, int, int], dict[str, Any]] = {}
    for record in frozen.get("records", []):
        key = _record_key(record)
        if key in indexed:
            raise ValueError(f"Duplicate frozen record: {key}")
        indexed[key] = record
    if set(indexed) != _expected_keys():
        raise ValueError("Frozen training matrix is not exactly 3 scenes x 3 folds x 3 seeds")

    records: list[dict[str, Any]] = []
    for key in sorted(indexed):
        record = indexed[key]
        clean = record.get("clean_equivalence", {})
        required_clean = {
            "status": "PASS",
            "prediction_mismatches": 0,
            "prediction_mismatch_rate": 0.0,
            "max_abs_logit_difference": 0.0,
            "mean_abs_logit_difference": 0.0,
            "gate_max": 0.0,
            "gated_adapter_output_norm_max": 0.0,
        }
        for name, value in required_clean.items():
            if clean.get(name) != value:
                raise ValueError(f"Frozen clean-equivalence mismatch for {key}: {name}")
        for path_name, hash_name in (
            ("b0_checkpoint_path", "b0_checkpoint_sha256"),
            ("cma_checkpoint_path", "cma_checkpoint_sha256"),
            ("validation_result_path", "validation_result_sha256"),
        ):
            artifact = resolve_asset_path(PROJECT_ROOT / record[path_name])
            if _sha256(artifact) != record[hash_name]:
                raise ValueError(f"Frozen artifact changed: {artifact}")
        validation = _read_json(resolve_asset_path(PROJECT_ROOT / record["validation_result_path"]))
        if validation.get("status") != "COMPLETE_VALIDATION_ONLY":
            raise ValueError(f"Incomplete validation record for {key}")
        if any(validation.get(name) is not False for name in (
            "test_coordinates_materialized", "test_metrics_computed", "test_data_accessed"
        )):
            raise ValueError(f"Validation record indicates prior test access for {key}")
        records.append({
            "scene": record["scene"],
            "scene_key": key[0],
            "fold": key[1],
            "initialization_seed": key[2],
            "split_path": record["split_path"],
            "split_sha256": record["split_sha256"],
            "b0_checkpoint_path": record["b0_checkpoint_path"],
            "b0_checkpoint_sha256": record["b0_checkpoint_sha256"],
            "cma_checkpoint_path": record["cma_checkpoint_path"],
            "cma_checkpoint_sha256": record["cma_checkpoint_sha256"],
        })

    core = {
        "protocol": PROTOCOL,
        "status": "SEALED_BEFORE_TEST_EVALUATION",
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "one-time matched SSRN-8 B0/CMA-v1 test evaluation after validation-only freezing",
        "frozen_training_manifest": {
            "path": str(FROZEN_TRAINING_PATH),
            "file_sha256": _sha256(frozen_path),
            "manifest_sha256": frozen_manifest_hash,
        },
        "formal_training_protocol_manifest_sha256": formal["manifest_sha256"],
        "architecture": {
            "backbone": "SSRN-8",
            "patch_size": PATCH_SIZE,
            "feature_dim": FEATURE_DIM,
            "cma_descriptor": "mask_only",
            "cma_bottleneck_dim": BOTTLENECK_DIM,
            "hard_clean_safe_gate": True,
            "cma_trainable_parameters": TRAINABLE_CMA_PARAMETERS,
        },
        "conditions": CONDITIONS,
        "corruption_generation": {
            "implementation": "FixedGridSpectralCorruptionDataset",
            "representation": "canonical_grid_normalized_zero_fill",
            "random_seed": "matched initialization seed",
            "mask_rule": "SHA-256-derived deterministic per sample_id, corruption type, severity, and initialization seed",
        },
        "aggregation": {
            "seen": "mean(Random-30, Contiguous-20)",
            "unseen_severity": "mean(Random-10, Random-50, Contiguous-10, Contiguous-30)",
            "seed_handling": "average three initialization seeds inside each scene-fold first",
            "independent_paired_units": "nine spatial folds",
            "scene_weighting": "equal scene weighting",
            "metrics": list(METRIC_NAMES),
            "per_class_accuracy": True,
        },
        "paired_inference": {
            "method": "paired spatial-fold bootstrap",
            "resampling_unit": "scene-fold after three-seed averaging",
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "confidence_interval": 0.95,
            "positive_fold_rule": "strictly greater than zero",
        },
        "decision_rule": {
            "FAIL_CLEAN_EQUIVALENCE": "any of 27 exact clean-equivalence audits fails",
            "STRONG_PASS": "27/27 exact clean equivalence, 3/3 positive scene-level Seen OA means, 9/9 positive fold-level Seen OA means, and nonnegative equal-scene Unseen-severity OA mean",
            "PASS": "27/27 exact clean equivalence, 3/3 positive scene-level Seen OA means, at least 7/9 positive fold-level Seen OA means, and nonnegative equal-scene Unseen-severity OA mean",
            "PARTIAL_PASS_HOLD": "Seen criterion passes but equal-scene Unseen-severity OA mean is negative",
            "HOLD": "otherwise",
        },
        "source_paths": SOURCE_PATHS,
        "source_sha256": {name: _sha256(resolve_asset_path(PROJECT_ROOT / path)) for name, path in SOURCE_PATHS.items()},
        "records": records,
        "test_coordinates_materialized": False,
        "test_metrics_computed": False,
        "test_data_accessed": False,
    }
    manifest = {**core, "manifest_sha256": _canonical_hash(core)}
    _write_json_new(target, manifest)
    print(json.dumps({
        "status": manifest["status"],
        "records": len(records),
        "manifest_sha256": manifest["manifest_sha256"],
        "test_data_accessed": False,
    }, indent=2), flush=True)


def _validate_test_manifest() -> tuple[dict[str, Any], str]:
    path = resolve_asset_path(PROJECT_ROOT / TEST_MANIFEST_PATH)
    manifest = _read_json(path)
    manifest_hash = _verify_canonical_manifest(manifest, label="Test evaluation")
    if manifest.get("protocol") != PROTOCOL or manifest.get("status") != "SEALED_BEFORE_TEST_EVALUATION":
        raise ValueError("SSRN test-evaluation protocol is not sealed")
    actual_sources = {name: _sha256(resolve_asset_path(PROJECT_ROOT / relative)) for name, relative in manifest["source_paths"].items()}
    if actual_sources != manifest.get("source_sha256"):
        raise ValueError("Evaluator, aggregator, or required implementation changed after test seal")
    frozen = manifest["frozen_training_manifest"]
    frozen_path = resolve_asset_path(PROJECT_ROOT / frozen["path"])
    if _sha256(frozen_path) != frozen["file_sha256"]:
        raise ValueError("Frozen training manifest changed after test seal")
    if _verify_canonical_manifest(_read_json(frozen_path), label="Frozen training") != frozen["manifest_sha256"]:
        raise ValueError("Frozen training manifest identity mismatch")
    indexed = {_record_key(record): record for record in manifest.get("records", [])}
    if len(indexed) != 27 or set(indexed) != _expected_keys():
        raise ValueError("Sealed test matrix is not exactly 27 matched pairs")
    if manifest.get("conditions") != CONDITIONS:
        raise ValueError("Sealed test conditions changed")
    return manifest, manifest_hash


def _load_scene(scene_key: str) -> tuple[dict[str, Any], EnviScene]:
    config = yaml.safe_load((resolve_asset_path(PROJECT_ROOT / SCENE_CONFIGS[scene_key])).read_text(encoding="utf-8"))
    root = resolve_asset_path(PROJECT_ROOT / config["directory"])
    scene = EnviScene.open(
        root / config["cube_header"],
        root / config["cube_file"],
        root / config["label_header"],
        root / config["label_file"],
        scene_id=str(config["scene_id"]),
        sensor_id=str(config["sensor_id"]),
    )
    return config, scene


def _load_train_test_split(path: Path, expected_hash: str) -> dict[str, np.ndarray]:
    """First protocol-permitted access to test coordinates."""
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata_json"]))
        if metadata.get("sha256") != expected_hash:
            raise ValueError(f"Split digest mismatch: {path}")
        return {
            "train": np.asarray(archive["train"], dtype=np.int64).copy(),
            "test": np.asarray(archive["test"], dtype=np.int64).copy(),
        }


def _loader(dataset) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_hyperspectral,
    )


def _classification_metrics(
    truth: list[np.ndarray],
    prediction: list[np.ndarray],
    *,
    classes: int,
    loss_sum: float,
    samples: int,
) -> dict[str, Any]:
    y_true = np.concatenate(truth)
    y_pred = np.concatenate(prediction)
    confusion = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(confusion, (y_true, y_pred), 1)
    diagonal = np.diag(confusion).astype(np.float64)
    row = confusion.sum(axis=1).astype(np.float64)
    column = confusion.sum(axis=0).astype(np.float64)
    per_class = np.divide(diagonal, row, out=np.zeros_like(diagonal), where=row > 0)
    f1 = np.divide(2.0 * diagonal, row + column, out=np.zeros_like(diagonal), where=(row + column) > 0)
    oa = float(diagonal.sum() / samples)
    expected = float(np.dot(row, column) / (samples * samples))
    kappa = float((oa - expected) / (1.0 - expected)) if expected < 1.0 else 1.0
    return {
        "oa": oa,
        "aa": float(per_class.mean()),
        "macro_f1": float(f1.mean()),
        "kappa": kappa,
        "loss": float(loss_sum / samples),
        "samples": int(samples),
        "per_class_accuracy": per_class.tolist(),
        "confusion_matrix": confusion.tolist(),
    }


@dataclass
class _AdapterAudit:
    gate_sum: float = 0.0
    gate_square_sum: float = 0.0
    gate_min: float = float("inf")
    gate_max: float = float("-inf")
    output_norm_sum: float = 0.0
    output_norm_max: float = 0.0
    samples: int = 0

    def update(self, diagnostics) -> None:
        gate = diagnostics.gate.detach()
        norm = diagnostics.adapter_output_norm.detach()
        self.gate_sum += float(gate.sum())
        self.gate_square_sum += float((gate * gate).sum())
        self.gate_min = min(self.gate_min, float(gate.min()))
        self.gate_max = max(self.gate_max, float(gate.max()))
        self.output_norm_sum += float(norm.sum())
        self.output_norm_max = max(self.output_norm_max, float(norm.max()))
        self.samples += int(gate.numel())

    def report(self) -> dict[str, float]:
        mean = self.gate_sum / self.samples
        variance = max(0.0, self.gate_square_sum / self.samples - mean * mean)
        return {
            "gate_mean": mean,
            "gate_std": variance ** 0.5,
            "gate_min": self.gate_min,
            "gate_max": self.gate_max,
            "adapter_output_norm_mean": self.output_norm_sum / self.samples,
            "adapter_output_norm_max": self.output_norm_max,
        }


@torch.no_grad()
def _evaluate_pair(
    model: ConditionalMissingnessAdapter,
    dataset,
    *,
    device: torch.device,
    classes: int,
    clean: bool,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    model.eval()
    b0_truth: list[np.ndarray] = []
    b0_prediction: list[np.ndarray] = []
    cma_truth: list[np.ndarray] = []
    cma_prediction: list[np.ndarray] = []
    b0_loss_sum = cma_loss_sum = 0.0
    samples = mismatches = difference_count = 0
    difference_sum = difference_max = 0.0
    audit = _AdapterAudit()
    for batch in _loader(dataset):
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        wavelength = batch["wavelength_nm"].to(device, non_blocking=True)
        mask = batch["band_valid_mask"].to(device, non_blocking=True)
        b0_logits = model.backbone(x)
        cma_logits, diagnostics = model(x, mask, wavelength, return_diagnostics=True)
        b0_loss_sum += float(torch.nn.functional.cross_entropy(b0_logits, y, reduction="sum"))
        cma_loss_sum += float(torch.nn.functional.cross_entropy(cma_logits, y, reduction="sum"))
        b0_truth.append(y.cpu().numpy())
        cma_truth.append(y.cpu().numpy())
        b0_prediction.append(b0_logits.argmax(dim=1).cpu().numpy())
        cma_prediction.append(cma_logits.argmax(dim=1).cpu().numpy())
        audit.update(diagnostics)
        if clean:
            difference = (b0_logits - cma_logits).abs()
            mismatches += int((b0_logits.argmax(dim=1) != cma_logits.argmax(dim=1)).sum())
            difference_sum += float(difference.sum())
            difference_count += int(difference.numel())
            difference_max = max(difference_max, float(difference.max()))
        samples += int(y.numel())
    b0 = _classification_metrics(
        b0_truth, b0_prediction, classes=classes, loss_sum=b0_loss_sum, samples=samples
    )
    cma = _classification_metrics(
        cma_truth, cma_prediction, classes=classes, loss_sum=cma_loss_sum, samples=samples
    )
    cma["adapter_diagnostics"] = audit.report()
    equivalence = None
    if clean:
        exact = (
            mismatches == 0
            and difference_max == 0.0
            and audit.gate_max == 0.0
            and audit.output_norm_max == 0.0
        )
        equivalence = {
            "status": "PASS" if exact else "FAIL",
            "exact_equivalence": exact,
            "samples": samples,
            "prediction_mismatches": mismatches,
            "prediction_mismatch_rate": mismatches / samples,
            "max_abs_logit_difference": difference_max,
            "mean_abs_logit_difference": difference_sum / difference_count,
            "gate_max": audit.gate_max,
            "gated_adapter_output_norm_max": audit.output_norm_max,
        }
        for metric in (*METRIC_NAMES, "loss", "per_class_accuracy", "confusion_matrix"):
            if b0[metric] != cma[metric]:
                raise RuntimeError(f"Clean B0/CMA metric mismatch despite hard gate: {metric}")
    return b0, cma, equivalence


def _sealed_record(manifest: dict[str, Any], key: tuple[str, int, int]) -> dict[str, Any]:
    for record in manifest["records"]:
        if _record_key(record) == key:
            return record
    raise ValueError(f"Missing sealed test record: {key}")


def _result_path(scene: str, fold: int, seed: int) -> Path:
    return resolve_asset_path(PROJECT_ROOT / RUN_ROOT) / scene / f"fold_{fold}" / f"init_{seed}" / "test_result.json"


def _evaluate_one(
    manifest: dict[str, Any],
    manifest_hash: str,
    *,
    scene_key: str,
    fold: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    key = (scene_key, fold, seed)
    sealed = _sealed_record(manifest, key)
    result_path = _result_path(*key)
    if result_path.exists():
        result = _read_json(result_path)
        if result.get("test_evaluation_manifest_sha256") != manifest_hash:
            raise ValueError(f"Existing result belongs to another test protocol: {result_path}")
        print(json.dumps({"status": "RESUME_COMPLETE", "scene": scene_key, "fold": fold, "seed": seed}), flush=True)
        return result
    if result_path.parent.exists():
        raise FileExistsError(f"Refusing to alter incomplete test directory: {result_path.parent}")
    for path_name, hash_name in (
        ("b0_checkpoint_path", "b0_checkpoint_sha256"),
        ("cma_checkpoint_path", "cma_checkpoint_sha256"),
    ):
        if _sha256(resolve_asset_path(PROJECT_ROOT / sealed[path_name])) != sealed[hash_name]:
            raise ValueError(f"Checkpoint changed after test seal: {sealed[path_name]}")

    _seed_everything(seed)
    config, scene = _load_scene(scene_key)
    split = _load_train_test_split(resolve_asset_path(PROJECT_ROOT / sealed["split_path"]), sealed["split_sha256"])
    band_mean, band_std = compute_band_statistics(scene.cube, split["train"])
    test = HyperspectralPatchDataset(
        scene,
        split["test"],
        patch_size=PATCH_SIZE,
        band_mean=band_mean,
        band_std=band_std,
        split_id=f"ssrn-formal-test:{scene_key}:fold-{fold}:init-{seed}:test",
    )
    backbone = SSRN8Adapter(
        num_bands=int(scene.cube.shape[-1]),
        num_classes=int(config["num_classes"]),
        patch_size=PATCH_SIZE,
        dropout=0.5,
    )
    b0_payload = torch.load(resolve_asset_path(PROJECT_ROOT / sealed["b0_checkpoint_path"]), map_location="cpu")
    expected_b0 = {
        "protocol": TRAINING_PROTOCOL,
        "formal_protocol_sha256": manifest["formal_training_protocol_manifest_sha256"],
        "scene_key": scene_key,
        "fold": fold,
        "initialization_seed": seed,
        "split_sha256": sealed["split_sha256"],
        "step": B0_STEP,
    }
    for name, value in expected_b0.items():
        if b0_payload.get(name) != value:
            raise ValueError(f"B0 checkpoint metadata mismatch for {key}: {name}")
    backbone.load_state_dict(b0_payload["model"], strict=True)
    model = ConditionalMissingnessAdapter(
        backbone,
        feature_dim=FEATURE_DIM,
        bottleneck_dim=BOTTLENECK_DIM,
        include_wavelength=False,
    ).to(device)
    if model.trainable_parameter_count() != TRAINABLE_CMA_PARAMETERS:
        raise ValueError("CMA-v1 trainable parameter count changed")
    cma_payload = torch.load(resolve_asset_path(PROJECT_ROOT / sealed["cma_checkpoint_path"]), map_location="cpu")
    expected_cma = {
        "protocol": TRAINING_PROTOCOL,
        "formal_protocol_sha256": manifest["formal_training_protocol_manifest_sha256"],
        "scene_key": scene_key,
        "fold": fold,
        "initialization_seed": seed,
        "split_sha256": sealed["split_sha256"],
        "step": CMA_STEP,
        "b0_checkpoint_sha256": sealed["b0_checkpoint_sha256"],
    }
    for name, value in expected_cma.items():
        if cma_payload.get(name) != value:
            raise ValueError(f"CMA checkpoint metadata mismatch for {key}: {name}")
    model.adapter.load_state_dict(cma_payload["adapter_state_dict"], strict=True)
    model.gate.load_state_dict(cma_payload["gate_state_dict"], strict=True)

    datasets: dict[str, Any] = {"clean": test}
    for condition in CONDITIONS:
        if condition["name"] != "clean":
            datasets[condition["name"]] = FixedGridSpectralCorruptionDataset(
                test,
                corruption=str(condition["type"]),
                severity=float(condition["severity"]),
                seed=seed,
            )
    evaluations: dict[str, dict[str, Any]] = {"B0": {}, "CMA": {}}
    clean_equivalence = None
    for condition in CONDITIONS:
        name = condition["name"]
        print(json.dumps({
            "status": "EVALUATE",
            "scene": scene_key,
            "fold": fold,
            "seed": seed,
            "condition": name,
        }), flush=True)
        b0, cma, equivalence = _evaluate_pair(
            model,
            datasets[name],
            device=device,
            classes=int(config["num_classes"]),
            clean=name == "clean",
        )
        evaluations["B0"][name] = b0
        evaluations["CMA"][name] = cma
        if equivalence is not None:
            clean_equivalence = equivalence
        print(json.dumps({
            "status": "CONDITION_COMPLETE",
            "scene": scene_key,
            "fold": fold,
            "seed": seed,
            "condition": name,
            "b0_oa": b0["oa"],
            "cma_oa": cma["oa"],
        }), flush=True)
    if clean_equivalence is None or clean_equivalence["status"] != "PASS":
        raise RuntimeError("Exact test clean-equivalence failed; result was not saved")
    result = {
        "status": "COMPLETE_TEST_EVALUATION",
        "protocol": PROTOCOL,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "test_metrics_used": True,
        "test_evaluation_manifest_sha256": manifest_hash,
        "scene": scene.scene_id,
        "scene_key": scene_key,
        "sensor": scene.sensor_id,
        "fold": fold,
        "initialization_seed": seed,
        "split_sha256": sealed["split_sha256"],
        "test_samples": int(len(test)),
        "b0_checkpoint_path": sealed["b0_checkpoint_path"],
        "b0_checkpoint_sha256": sealed["b0_checkpoint_sha256"],
        "cma_checkpoint_path": sealed["cma_checkpoint_path"],
        "cma_checkpoint_sha256": sealed["cma_checkpoint_sha256"],
        "clean_equivalence": clean_equivalence,
        "evaluations": evaluations,
    }
    _write_json_new(result_path, result)
    seen_delta = statistics.mean(
        evaluations["CMA"][name]["oa"] - evaluations["B0"][name]["oa"]
        for name in ("random_drop_30", "contiguous_drop_20")
    )
    unseen_delta = statistics.mean(
        evaluations["CMA"][name]["oa"] - evaluations["B0"][name]["oa"]
        for name in ("random_drop_10", "random_drop_50", "contiguous_drop_10", "contiguous_drop_30")
    )
    print(json.dumps({
        "status": "COMPLETE_RUN",
        "scene": scene_key,
        "fold": fold,
        "seed": seed,
        "seen_delta_oa": seen_delta,
        "unseen_severity_delta_oa": unseen_delta,
        "clean_equivalence": "PASS",
    }), flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def evaluate_matrix(
    scenes: list[str],
    folds: list[int],
    seeds: list[int],
    device: torch.device,
) -> None:
    manifest, manifest_hash = _validate_test_manifest()
    planned = [(scene, fold, seed) for scene in scenes for fold in folds for seed in seeds]
    print(json.dumps({
        "status": "STARTED_TEST_EVALUATION",
        "runs": len(planned),
        "scenes": scenes,
        "folds": folds,
        "seeds": seeds,
        "manifest_sha256": manifest_hash,
    }), flush=True)
    for index, (scene, fold, seed) in enumerate(planned, start=1):
        _evaluate_one(
            manifest,
            manifest_hash,
            scene_key=scene,
            fold=fold,
            seed=seed,
            device=device,
        )
        print(json.dumps({
            "status": "TEST_MATRIX_PROGRESS",
            "completed_in_invocation": index,
            "planned_in_invocation": len(planned),
        }), flush=True)
    print(json.dumps({"status": "TEST_EVALUATION_INVOCATION_COMPLETE", "runs": len(planned)}), flush=True)


def _mean(values: list[float]) -> float:
    if not values:
        raise ValueError("Cannot average an empty list")
    return float(statistics.mean(values))


def _sample_std(values: list[float]) -> float:
    return float(statistics.stdev(values)) if len(values) > 1 else 0.0


def _bootstrap(values: list[float], *, offset: int) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (9,):
        raise ValueError(f"Expected nine independent fold deltas, got {array.shape}")
    rng = np.random.default_rng(BOOTSTRAP_SEED + offset)
    indices = rng.integers(0, len(array), size=(BOOTSTRAP_SAMPLES, len(array)))
    means = array[indices].mean(axis=1)
    return {
        "mean": float(array.mean()),
        "lower_95": float(np.quantile(means, 0.025)),
        "upper_95": float(np.quantile(means, 0.975)),
        "positive_fold_count": int(np.count_nonzero(array > 0)),
        "nonnegative_fold_count": int(np.count_nonzero(array >= 0)),
        "total_fold_count": 9,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED + offset,
        "resampling_unit": "spatial_fold_after_three_seed_mean",
    }


def _endpoint_value(record: dict[str, Any], group: str, endpoint: str, metric: str) -> float:
    evaluations = record["evaluations"][group]
    if endpoint == "clean":
        return float(evaluations["clean"][metric])
    if endpoint == "seen_mean":
        names = ("random_drop_30", "contiguous_drop_20")
    elif endpoint == "unseen_severity_mean":
        names = ("random_drop_10", "random_drop_50", "contiguous_drop_10", "contiguous_drop_30")
    else:
        raise ValueError(f"Unknown endpoint: {endpoint}")
    return _mean([float(evaluations[name][metric]) for name in names])


def _load_completed_records(manifest: dict[str, Any], manifest_hash: str) -> list[dict[str, Any]]:
    indexed = {_record_key(item): item for item in manifest["records"]}
    records = []
    for key in sorted(_expected_keys()):
        path = _result_path(*key)
        if not path.is_file():
            raise FileNotFoundError(f"Missing formal test result: {path}")
        record = _read_json(path)
        sealed = indexed[key]
        if record.get("status") != "COMPLETE_TEST_EVALUATION" or record.get("test_metrics_used") is not True:
            raise ValueError(f"Incomplete formal test result: {path}")
        if record.get("test_evaluation_manifest_sha256") != manifest_hash:
            raise ValueError(f"Test result cites a different manifest: {path}")
        for name in ("split_sha256", "b0_checkpoint_sha256", "cma_checkpoint_sha256"):
            if record.get(name) != sealed.get(name):
                raise ValueError(f"Sealed identity mismatch for {name}: {path}")
        clean = record.get("clean_equivalence", {})
        required = {
            "status": "PASS",
            "exact_equivalence": True,
            "prediction_mismatches": 0,
            "prediction_mismatch_rate": 0.0,
            "max_abs_logit_difference": 0.0,
            "mean_abs_logit_difference": 0.0,
            "gate_max": 0.0,
            "gated_adapter_output_norm_max": 0.0,
        }
        for name, value in required.items():
            if clean.get(name) != value:
                raise ValueError(f"Clean-equivalence failure in {path}: {name}")
        if set(record.get("evaluations", {}).get("B0", {})) != set(CONDITION_NAMES):
            raise ValueError(f"B0 condition matrix mismatch: {path}")
        if set(record.get("evaluations", {}).get("CMA", {})) != set(CONDITION_NAMES):
            raise ValueError(f"CMA condition matrix mismatch: {path}")
        for group in ("B0", "CMA"):
            for condition in CONDITION_NAMES:
                metrics = record["evaluations"][group][condition]
                for metric in METRIC_NAMES:
                    value = float(metrics[metric])
                    if not np.isfinite(value):
                        raise ValueError(f"Non-finite {metric}: {path}")
                classes = len(metrics["per_class_accuracy"])
                if classes < 2 or len(metrics["confusion_matrix"]) != classes:
                    raise ValueError(f"Per-class metric shape mismatch: {path}")
        record["source_path"] = str(path.relative_to(PROJECT_ROOT))
        record["source_sha256"] = _sha256(path)
        records.append(record)
    return records


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_key = {_record_key(record): record for record in records}
    fold_records: list[dict[str, Any]] = []
    for scene in SCENES:
        for fold in FOLDS:
            seed_records = [by_key[(scene, fold, seed)] for seed in INIT_SEEDS]
            condition_data: dict[str, Any] = {}
            for condition in CONDITION_NAMES:
                condition_data[condition] = {}
                for group in ("B0", "CMA"):
                    condition_data[condition][group] = {
                        metric: {
                            "mean": _mean([float(item["evaluations"][group][condition][metric]) for item in seed_records]),
                            "seed_sample_std": _sample_std([float(item["evaluations"][group][condition][metric]) for item in seed_records]),
                        }
                        for metric in METRIC_NAMES
                    }
                condition_data[condition]["delta"] = {
                    metric: condition_data[condition]["CMA"][metric]["mean"] - condition_data[condition]["B0"][metric]["mean"]
                    for metric in METRIC_NAMES
                }
            endpoints: dict[str, Any] = {}
            for endpoint in ENDPOINT_NAMES:
                endpoints[endpoint] = {}
                for group in ("B0", "CMA"):
                    endpoints[endpoint][group] = {
                        metric: _mean([_endpoint_value(item, group, endpoint, metric) for item in seed_records])
                        for metric in METRIC_NAMES
                    }
                endpoints[endpoint]["delta"] = {
                    metric: endpoints[endpoint]["CMA"][metric] - endpoints[endpoint]["B0"][metric]
                    for metric in METRIC_NAMES
                }
            fold_records.append({
                "scene_key": scene,
                "scene": seed_records[0]["scene"],
                "fold": fold,
                "initialization_seeds": list(INIT_SEEDS),
                "conditions": condition_data,
                "endpoints": endpoints,
            })

    scene_records: dict[str, Any] = {}
    for scene in SCENES:
        items = [item for item in fold_records if item["scene_key"] == scene]
        conditions: dict[str, Any] = {}
        for condition in CONDITION_NAMES:
            conditions[condition] = {}
            for group in ("B0", "CMA"):
                conditions[condition][group] = {
                    metric: {
                        "mean": _mean([item["conditions"][condition][group][metric]["mean"] for item in items]),
                        "fold_sample_std": _sample_std([item["conditions"][condition][group][metric]["mean"] for item in items]),
                    }
                    for metric in METRIC_NAMES
                }
            conditions[condition]["delta"] = {
                metric: {
                    "mean": _mean([item["conditions"][condition]["delta"][metric] for item in items]),
                    "fold_sample_std": _sample_std([item["conditions"][condition]["delta"][metric] for item in items]),
                }
                for metric in METRIC_NAMES
            }
        endpoints: dict[str, Any] = {}
        for endpoint in ENDPOINT_NAMES:
            endpoints[endpoint] = {}
            for group in ("B0", "CMA"):
                endpoints[endpoint][group] = {
                    metric: {
                        "mean": _mean([item["endpoints"][endpoint][group][metric] for item in items]),
                        "fold_sample_std": _sample_std([item["endpoints"][endpoint][group][metric] for item in items]),
                    }
                    for metric in METRIC_NAMES
                }
            endpoints[endpoint]["delta"] = {
                metric: {
                    "mean": _mean([item["endpoints"][endpoint]["delta"][metric] for item in items]),
                    "fold_sample_std": _sample_std([item["endpoints"][endpoint]["delta"][metric] for item in items]),
                }
                for metric in METRIC_NAMES
            }
        scene_records[scene] = {
            "scene": items[0]["scene"],
            "conditions": conditions,
            "endpoints": endpoints,
            "positive_seen_oa_folds": int(sum(item["endpoints"]["seen_mean"]["delta"]["oa"] > 0 for item in items)),
        }

    condition_inference: dict[str, Any] = {}
    offset = 0
    for condition in CONDITION_NAMES:
        condition_inference[condition] = {}
        for metric in METRIC_NAMES:
            values = [item["conditions"][condition]["delta"][metric] for item in fold_records]
            condition_inference[condition][metric] = _bootstrap(values, offset=offset)
            offset += 1
    endpoint_inference: dict[str, Any] = {}
    for endpoint in ENDPOINT_NAMES:
        endpoint_inference[endpoint] = {}
        for metric in METRIC_NAMES:
            values = [item["endpoints"][endpoint]["delta"][metric] for item in fold_records]
            endpoint_inference[endpoint][metric] = _bootstrap(values, offset=offset)
            offset += 1

    equal_scene: dict[str, Any] = {}
    for endpoint in ENDPOINT_NAMES:
        equal_scene[endpoint] = {}
        for group in ("B0", "CMA"):
            equal_scene[endpoint][group] = {
                metric: {
                    "mean": _mean([scene_records[scene]["endpoints"][endpoint][group][metric]["mean"] for scene in SCENES]),
                    "scene_sample_std": _sample_std([scene_records[scene]["endpoints"][endpoint][group][metric]["mean"] for scene in SCENES]),
                }
                for metric in METRIC_NAMES
            }
        equal_scene[endpoint]["delta"] = {
            metric: {
                "mean": _mean([scene_records[scene]["endpoints"][endpoint]["delta"][metric]["mean"] for scene in SCENES]),
                "scene_sample_std": _sample_std([scene_records[scene]["endpoints"][endpoint]["delta"][metric]["mean"] for scene in SCENES]),
            }
            for metric in METRIC_NAMES
        }

    clean_passes = sum(record["clean_equivalence"]["status"] == "PASS" for record in records)
    positive_scene_seen = sum(scene_records[scene]["endpoints"]["seen_mean"]["delta"]["oa"]["mean"] > 0 for scene in SCENES)
    positive_fold_seen = endpoint_inference["seen_mean"]["oa"]["positive_fold_count"]
    unseen_delta = equal_scene["unseen_severity_mean"]["delta"]["oa"]["mean"]
    if clean_passes != 27:
        decision = "FAIL_CLEAN_EQUIVALENCE"
        rationale = "At least one exact clean-equivalence audit failed."
    elif positive_scene_seen == 3 and positive_fold_seen == 9 and unseen_delta >= 0:
        decision = "STRONG_PASS"
        rationale = "All scene and fold Seen OA gains are positive, Unseen-severity OA is nonnegative, and exact clean equivalence holds."
    elif positive_scene_seen == 3 and positive_fold_seen >= 7 and unseen_delta >= 0:
        decision = "PASS"
        rationale = "All scene Seen OA gains and at least seven fold gains are positive, Unseen-severity OA is nonnegative, and exact clean equivalence holds."
    elif positive_scene_seen == 3 and positive_fold_seen >= 7:
        decision = "PARTIAL_PASS_HOLD"
        rationale = "The Seen criterion passes, but the preregistered Unseen-severity OA mean is negative."
    else:
        decision = "HOLD"
        rationale = "The preregistered independent CNN cross-backbone Seen criterion was not met."
    return {
        "fold_records": fold_records,
        "scene_records": scene_records,
        "equal_scene": equal_scene,
        "condition_fold_inference": condition_inference,
        "endpoint_fold_inference": endpoint_inference,
        "clean_equivalence_passes": clean_passes,
        "positive_scene_seen_oa": positive_scene_seen,
        "positive_fold_seen_oa": positive_fold_seen,
        "decision": decision,
        "decision_rationale": rationale,
    }


def _csv_text(rows: list[list[Any]]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerows(rows)
    return stream.getvalue()


def _raw_metrics_csv(records: list[dict[str, Any]]) -> str:
    rows: list[list[Any]] = [[
        "scene", "fold", "initialization_seed", "model", "condition", "condition_group",
        "oa", "aa", "macro_f1", "kappa", "loss", "samples",
    ]]
    groups = {item["name"]: item["group"] for item in CONDITIONS}
    for record in records:
        for model in ("B0", "CMA"):
            for condition in CONDITION_NAMES:
                metrics = record["evaluations"][model][condition]
                rows.append([
                    record["scene"], record["fold"], record["initialization_seed"], model,
                    condition, groups[condition], metrics["oa"], metrics["aa"],
                    metrics["macro_f1"], metrics["kappa"], metrics["loss"], metrics["samples"],
                ])
    return _csv_text(rows)


def _fold_csv(aggregate: dict[str, Any]) -> str:
    rows: list[list[Any]] = [[
        "scene", "fold", "condition", "model", "oa_mean", "aa_mean", "macro_f1_mean", "kappa_mean",
        "delta_oa_pp", "delta_aa_pp", "delta_macro_f1_pp", "delta_kappa_pp",
    ]]
    for item in aggregate["fold_records"]:
        for condition in CONDITION_NAMES:
            data = item["conditions"][condition]
            for model in ("B0", "CMA"):
                rows.append([
                    item["scene"], item["fold"], condition, model,
                    data[model]["oa"]["mean"], data[model]["aa"]["mean"],
                    data[model]["macro_f1"]["mean"], data[model]["kappa"]["mean"],
                    100.0 * data["delta"]["oa"] if model == "CMA" else 0.0,
                    100.0 * data["delta"]["aa"] if model == "CMA" else 0.0,
                    100.0 * data["delta"]["macro_f1"] if model == "CMA" else 0.0,
                    100.0 * data["delta"]["kappa"] if model == "CMA" else 0.0,
                ])
    return _csv_text(rows)


def _scene_csv(aggregate: dict[str, Any]) -> str:
    rows: list[list[Any]] = [[
        "scene", "condition", "model", "oa_mean", "oa_fold_std", "aa_mean", "macro_f1_mean", "kappa_mean",
        "delta_oa_pp", "delta_aa_pp", "delta_macro_f1_pp", "delta_kappa_pp",
    ]]
    for scene in SCENES:
        item = aggregate["scene_records"][scene]
        for condition in CONDITION_NAMES:
            data = item["conditions"][condition]
            for model in ("B0", "CMA"):
                rows.append([
                    item["scene"], condition, model,
                    data[model]["oa"]["mean"], data[model]["oa"]["fold_sample_std"],
                    data[model]["aa"]["mean"], data[model]["macro_f1"]["mean"], data[model]["kappa"]["mean"],
                    100.0 * data["delta"]["oa"]["mean"] if model == "CMA" else 0.0,
                    100.0 * data["delta"]["aa"]["mean"] if model == "CMA" else 0.0,
                    100.0 * data["delta"]["macro_f1"]["mean"] if model == "CMA" else 0.0,
                    100.0 * data["delta"]["kappa"]["mean"] if model == "CMA" else 0.0,
                ])
    return _csv_text(rows)


def _per_class_csv(records: list[dict[str, Any]]) -> str:
    rows: list[list[Any]] = [[
        "scene", "fold", "initialization_seed", "model", "condition", "class_index", "accuracy",
    ]]
    for record in records:
        for model in ("B0", "CMA"):
            for condition in CONDITION_NAMES:
                values = record["evaluations"][model][condition]["per_class_accuracy"]
                for class_index, value in enumerate(values, start=1):
                    rows.append([
                        record["scene"], record["fold"], record["initialization_seed"],
                        model, condition, class_index, value,
                    ])
    return _csv_text(rows)


def _markdown(report: dict[str, Any]) -> str:
    aggregate = report["aggregate"]
    lines = [
        "# SSRN-8 CMA-v1 Formal Test Results",
        "",
        f"**Decision: {aggregate['decision']}** — {aggregate['decision_rationale']}",
        "",
        "This is the one-time test evaluation sealed after all 27 matched B0/CMA training pairs were frozen. Three initialization seeds are averaged inside each spatial fold before inference; the independent paired sample size is nine folds, not 27 runs.",
        "",
        "## Exact clean equivalence",
        "",
        f"**{aggregate['clean_equivalence_passes']}/27 PASS.** Every matched test instance has zero clean prediction mismatch, zero clean logit difference, zero clean gate, and zero gated adapter output.",
        "",
        "## Scene-level OA",
        "",
        "| Scene | B0 Clean | CMA Clean | B0 Seen | CMA Seen | Seen Δ (pp) | B0 Unseen severity | CMA Unseen severity | Unseen Δ (pp) | Positive Seen folds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scene in SCENES:
        item = aggregate["scene_records"][scene]
        clean = item["endpoints"]["clean"]
        seen = item["endpoints"]["seen_mean"]
        unseen = item["endpoints"]["unseen_severity_mean"]
        lines.append(
            f"| {item['scene']} | {100*clean['B0']['oa']['mean']:.2f} | {100*clean['CMA']['oa']['mean']:.2f} | "
            f"{100*seen['B0']['oa']['mean']:.2f} | {100*seen['CMA']['oa']['mean']:.2f} | "
            f"{100*seen['delta']['oa']['mean']:+.2f} | {100*unseen['B0']['oa']['mean']:.2f} | "
            f"{100*unseen['CMA']['oa']['mean']:.2f} | {100*unseen['delta']['oa']['mean']:+.2f} | "
            f"{item['positive_seen_oa_folds']}/3 |"
        )
    seen_stats = aggregate["endpoint_fold_inference"]["seen_mean"]["oa"]
    unseen_stats = aggregate["endpoint_fold_inference"]["unseen_severity_mean"]["oa"]
    lines.extend([
        "",
        "## Paired fold-level inference",
        "",
        f"- Seen OA: **{100*seen_stats['mean']:+.2f} pp**, 95% bootstrap CI [{100*seen_stats['lower_95']:+.2f}, {100*seen_stats['upper_95']:+.2f}] pp; **{seen_stats['positive_fold_count']}/9** positive folds.",
        f"- Unseen-severity OA: **{100*unseen_stats['mean']:+.2f} pp**, 95% bootstrap CI [{100*unseen_stats['lower_95']:+.2f}, {100*unseen_stats['upper_95']:+.2f}] pp; **{unseen_stats['positive_fold_count']}/9** positive folds.",
        "",
        "## Condition-level OA",
        "",
        "| Condition | Equal-scene B0 OA | Equal-scene CMA OA | ΔOA (pp) | 95% fold-bootstrap CI (pp) | Positive folds |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for condition in CONDITION_NAMES:
        scene_b0 = _mean([
            aggregate["scene_records"][scene]["conditions"][condition]["B0"]["oa"]["mean"]
            for scene in SCENES
        ])
        scene_cma = _mean([
            aggregate["scene_records"][scene]["conditions"][condition]["CMA"]["oa"]["mean"]
            for scene in SCENES
        ])
        stats = aggregate["condition_fold_inference"][condition]["oa"]
        lines.append(
            f"| {condition} | {100*scene_b0:.2f} | {100*scene_cma:.2f} | {100*stats['mean']:+.2f} | "
            f"[{100*stats['lower_95']:+.2f}, {100*stats['upper_95']:+.2f}] | {stats['positive_fold_count']}/9 |"
        )
    lines.extend([
        "",
        "## Metric and class-level outputs",
        "",
        "OA, AA, Macro-F1, Kappa, loss, confusion matrices, and per-class accuracy are retained for every model, scene, fold, initialization seed, and condition. The companion CSV files provide raw, fold-level, scene-level, and per-class views.",
        "",
        "## Scope",
        "",
        "This experiment is an independent CNN cross-backbone replication using frozen SSRN-8 B0 states and the unchanged mask-only CMA-v1. It tests transfer beyond the original Mamba and Transformer backbones, but does not establish universal architecture independence.",
    ])
    return "\n".join(lines) + "\n"


def aggregate_results() -> None:
    manifest, manifest_hash = _validate_test_manifest()
    records = _load_completed_records(manifest, manifest_hash)
    aggregate = _aggregate(records)
    report = {
        "status": "COMPLETE_SSRN_FORMAL_TEST_EVALUATION",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": PROTOCOL,
        "test_evaluation_manifest_path": str(TEST_MANIFEST_PATH),
        "test_evaluation_manifest_sha256": manifest_hash,
        "records": [{
            "scene": item["scene"],
            "scene_key": item["scene_key"],
            "fold": item["fold"],
            "initialization_seed": item["initialization_seed"],
            "source_path": item["source_path"],
            "source_sha256": item["source_sha256"],
            "clean_equivalence": item["clean_equivalence"],
        } for item in records],
        "aggregate": aggregate,
    }
    output_dir = resolve_asset_path(PROJECT_ROOT / REPORT_DIR)
    targets = {
        output_dir / "ssrn_test_results.json": json.dumps(report, indent=2, sort_keys=True) + "\n",
        output_dir / "ssrn_test_summary.md": _markdown(report),
        output_dir / "ssrn_test_raw_metrics.csv": _raw_metrics_csv(records),
        output_dir / "ssrn_test_fold_summary.csv": _fold_csv(aggregate),
        output_dir / "ssrn_test_scene_summary.csv": _scene_csv(aggregate),
        output_dir / "ssrn_test_per_class_accuracy.csv": _per_class_csv(records),
    }
    existing = [path for path in targets if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite formal reports: {existing}")
    for path, text in targets.items():
        _write_text_new(path, text)
    print(json.dumps({
        "status": report["status"],
        "decision": aggregate["decision"],
        "clean_equivalence_passes": aggregate["clean_equivalence_passes"],
        "seen_delta_oa": aggregate["endpoint_fold_inference"]["seen_mean"]["oa"]["mean"],
        "unseen_severity_delta_oa": aggregate["endpoint_fold_inference"]["unseen_severity_mean"]["oa"]["mean"],
        "positive_seen_folds": aggregate["positive_fold_seen_oa"],
    }, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("seal", "evaluate", "aggregate"), required=True)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    parser.add_argument("--folds", nargs="+", type=int, default=list(FOLDS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(INIT_SEEDS))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.phase == "seal":
        seal_test_protocol()
        return
    if args.phase == "aggregate":
        aggregate_results()
        return
    scenes = [scene for scene in SCENES if scene in set(args.scenes)]
    folds = sorted(set(args.folds))
    seeds = sorted(set(args.seeds))
    if not scenes:
        parser.error("--scenes must be non-empty")
    if not folds or any(fold not in FOLDS for fold in folds):
        parser.error("--folds must be a non-empty subset of 1 2 3")
    if not seeds or any(seed not in INIT_SEEDS for seed in seeds):
        parser.error(f"--seeds must be a non-empty subset of {INIT_SEEDS}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    evaluate_matrix(scenes, folds, seeds, device)


if __name__ == "__main__":
    main()
