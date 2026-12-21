"""Seal, train, and freeze the formal SSRN cross-backbone protocol.

The training phase is strictly train/validation only.  Test coordinates are
not materialized until a separate evaluator is sealed after all 27 matched
B0/CMA pairs have been completed and frozen.
"""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader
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
from lambda_mamba.models.conditional_missingness_adapter import (  # noqa: E402
    ConditionalMissingnessAdapter,
    DESCRIPTOR_NAMES,
)
from lambda_mamba.models.ssrn_adapter import (  # noqa: E402
    SSRN8Adapter,
    SSRN_REFERENCE_COMMIT,
    SSRN_REFERENCE_REPOSITORY,
)


PROTOCOL = "ssrn_cross_backbone_formal_v1"
SCENES = ("hanchuan", "honghu", "salinas")
FOLDS = (1, 2, 3)
INIT_SEEDS = (20260911, 20260912, 20260913)
SCENE_CONFIGS = {
    "hanchuan": "configs/dataset/whu_hi_hanchuan.yaml",
    "honghu": "configs/dataset/whu_hi_honghu.yaml",
    "salinas": "configs/dataset/salinas_aviris.yaml",
}
PATCH_SIZE = 7
B0_OPTIMIZATION = {
    "optimizer": "Adam",
    "batch_size": 16,
    "learning_rate": 5e-4,
    "weight_decay": 5e-3,
    "steps": 2400,
}
CMA_OPTIMIZATION = {
    "optimizer": "AdamW",
    "batch_size": 16,
    "learning_rate": 3e-3,
    "weight_decay": 1e-4,
    "steps": 400,
}
TRAINING_MIXTURE = {
    "clean": 0.85,
    "random_drop_30": 0.075,
    "contiguous_drop_20": 0.075,
}
TRAINING_RATIO_UNITS = {"clean": 34, "random_drop_30": 3, "contiguous_drop_20": 3}
TEST_CONDITIONS = [
    {"name": "clean", "group": "clean", "type": None, "severity": None},
    {"name": "random_drop_30", "group": "seen", "type": "random_drop", "severity": 0.30},
    {"name": "contiguous_drop_20", "group": "seen", "type": "contiguous_drop", "severity": 0.20},
    {"name": "random_drop_10", "group": "unseen_severity", "type": "random_drop", "severity": 0.10},
    {"name": "random_drop_50", "group": "unseen_severity", "type": "random_drop", "severity": 0.50},
    {"name": "contiguous_drop_10", "group": "unseen_severity", "type": "contiguous_drop", "severity": 0.10},
    {"name": "contiguous_drop_30", "group": "unseen_severity", "type": "contiguous_drop", "severity": 0.30},
]
PROTOCOL_PATH = resolve_asset_path("reports/cross_backbone/ssrn_formal_protocol_v1.json")
FROZEN_PATH = resolve_asset_path("reports/cross_backbone/ssrn_training_frozen_manifest_v1.json")
RUN_ROOT = resolve_asset_path("runs/cross_backbone/ssrn_formal_v1")
DEVELOPMENT_RESULT = resolve_asset_path("reports/cross_backbone/ssrn_cma_lr_tuning_v1/"
    "hanchuan_fold_1_init_20260912/ssrn_cma_lr_tuning_result.json")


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
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_json_replace(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _torch_save_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _state_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _load_scene(scene_key: str) -> tuple[dict[str, Any], EnviScene]:
    config = yaml.safe_load((resolve_asset_path(PROJECT_ROOT / SCENE_CONFIGS[scene_key])).read_text(encoding="utf-8"))
    root = resolve_asset_path(PROJECT_ROOT / config["directory"])
    scene = EnviScene.open(
        root / config["cube_header"], root / config["cube_file"],
        root / config["label_header"], root / config["label_file"],
        scene_id=str(config["scene_id"]), sensor_id=str(config["sensor_id"]),
    )
    return config, scene


def _split_entries() -> tuple[dict[tuple[str, int], dict[str, Any]], Path]:
    path = resolve_asset_path(PROJECT_ROOT / "reports/cross_backbone/spectralformer_replication_manifest.json")
    document = _read_json(path)
    if document.get("protocol") != "spectralformer_independent_spatial_replication_v1":
        raise ValueError("Unexpected spatial-split manifest")
    result: dict[tuple[str, int], dict[str, Any]] = {}
    for entry in document.get("folds", []):
        split_path = str(entry["split_path"])
        scene_key = split_path.split("/")[-3]
        key = (scene_key, int(entry["fold"]))
        if key in result:
            raise ValueError(f"Duplicate split entry: {key}")
        result[key] = entry
    expected = {(scene, fold) for scene in SCENES for fold in FOLDS}
    if set(result) != expected:
        raise ValueError(f"Spatial split matrix mismatch: {sorted(set(result) ^ expected)}")
    return result, path


def _load_train_val_only(path: Path, expected_hash: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as archive:
        # The test member is deliberately never indexed in the training phase.
        train = np.asarray(archive["train"], dtype=np.int64).copy()
        validation = np.asarray(archive["val"], dtype=np.int64).copy()
        metadata = json.loads(str(archive["metadata_json"]))
    if metadata.get("sha256") != expected_hash:
        raise ValueError(f"Split hash mismatch for {path}")
    return {"train": train, "val": validation}, metadata


def _loader(dataset, *, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=True,
        generator=torch.Generator().manual_seed(seed),
        drop_last=False,
        collate_fn=collate_hyperspectral,
    )


@torch.no_grad()
def _evaluate_backbone(model: SSRN8Adapter, dataset, device: torch.device, seed: int) -> dict[str, Any]:
    model.eval()
    correct = samples = 0
    loss_sum = 0.0
    for batch in _loader(dataset, batch_size=32, shuffle=False, seed=seed):
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        logits = model(x)
        loss_sum += float(nn.functional.cross_entropy(logits, y, reduction="sum"))
        correct += int((logits.argmax(dim=1) == y).sum())
        samples += int(y.numel())
    return {"oa": 100.0 * correct / samples, "loss": loss_sum / samples, "samples": samples}


@torch.no_grad()
def _evaluate_cma(model: ConditionalMissingnessAdapter, dataset, device: torch.device, seed: int) -> dict[str, Any]:
    model.eval()
    correct = samples = 0
    loss_sum = 0.0
    for batch in _loader(dataset, batch_size=32, shuffle=False, seed=seed):
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        wavelength = batch["wavelength_nm"].to(device, non_blocking=True)
        mask = batch["band_valid_mask"].to(device, non_blocking=True)
        logits = model(x, mask, wavelength)
        loss_sum += float(nn.functional.cross_entropy(logits, y, reduction="sum"))
        correct += int((logits.argmax(dim=1) == y).sum())
        samples += int(y.numel())
    return {"oa": 100.0 * correct / samples, "loss": loss_sum / samples, "samples": samples}


@torch.no_grad()
def _clean_audit(model: ConditionalMissingnessAdapter, dataset, device: torch.device, seed: int) -> dict[str, Any]:
    model.eval()
    samples = mismatches = 0
    difference_sum = maximum = gate_max = output_max = 0.0
    for batch in _loader(dataset, batch_size=32, shuffle=False, seed=seed):
        x = batch["x"].to(device, non_blocking=True)
        wavelength = batch["wavelength_nm"].to(device, non_blocking=True)
        mask = batch["band_valid_mask"].to(device, non_blocking=True)
        b0 = model.backbone(x)
        adapted, diagnostics = model(x, mask, wavelength, return_diagnostics=True)
        difference = (b0 - adapted).abs()
        mismatches += int((b0.argmax(dim=1) != adapted.argmax(dim=1)).sum())
        samples += int(x.shape[0])
        difference_sum += float(difference.sum())
        maximum = max(maximum, float(difference.max()))
        gate_max = max(gate_max, float(diagnostics.gate.abs().max()))
        output_max = max(output_max, float(diagnostics.adapter_output_norm.max()))
    exact = mismatches == 0 and maximum == 0.0 and gate_max == 0.0 and output_max == 0.0
    return {
        "status": "PASS" if exact else "FAIL",
        "exact_equivalence": exact,
        "samples": samples,
        "prediction_mismatches": mismatches,
        "prediction_mismatch_rate": mismatches / samples,
        "max_abs_logit_difference": maximum,
        "mean_abs_logit_difference": difference_sum / (samples * model.backbone.num_classes),
        "gate_max": gate_max,
        "gated_adapter_output_norm_max": output_max,
    }


def _protocol_path() -> Path:
    return resolve_asset_path(PROJECT_ROOT / PROTOCOL_PATH)


def _run_dir(scene: str, fold: int, seed: int) -> Path:
    return resolve_asset_path(PROJECT_ROOT / RUN_ROOT) / scene / f"fold_{fold}" / f"init_{seed}"


def _record(protocol: dict[str, Any], scene: str, fold: int, seed: int) -> dict[str, Any]:
    for record in protocol["records"]:
        if (record["scene_key"], record["fold"], record["initialization_seed"]) == (scene, fold, seed):
            return record
    raise ValueError(f"Missing protocol record for {(scene, fold, seed)}")


def _validate_protocol() -> dict[str, Any]:
    path = _protocol_path()
    protocol = _read_json(path)
    if protocol.get("status") != "SEALED_BEFORE_FORMAL_TRAINING":
        raise ValueError("Formal SSRN protocol is not sealed")
    manifest_hash = protocol.pop("manifest_sha256")
    if _canonical_hash(protocol) != manifest_hash:
        raise ValueError("Formal protocol content hash mismatch")
    protocol["manifest_sha256"] = manifest_hash
    actual_sources = {
        name: _sha256(resolve_asset_path(PROJECT_ROOT / relative))
        for name, relative in protocol["source_paths"].items()
    }
    if actual_sources != protocol["source_sha256"]:
        raise ValueError("Formal training implementation changed after protocol seal")
    development = resolve_asset_path(PROJECT_ROOT / protocol["development_selection"]["path"])
    if _sha256(development) != protocol["development_selection"]["sha256"]:
        raise ValueError("Development selection result changed after protocol seal")
    return protocol


def seal_protocol() -> None:
    splits, split_manifest = _split_entries()
    development_path = resolve_asset_path(PROJECT_ROOT / DEVELOPMENT_RESULT)
    development = _read_json(development_path)
    if development.get("decision") != "DEVELOPMENT_GAIN_FOUND_FREEZE_BEFORE_TEST":
        raise ValueError("Development selection did not authorize formal freezing")
    selected = development["selected_record"]
    if float(selected["learning_rate"]) != CMA_OPTIMIZATION["learning_rate"] or int(selected["step"]) != CMA_OPTIMIZATION["steps"]:
        raise ValueError("Formal CMA settings differ from development selection")
    if development.get("test_data_accessed") is not False:
        raise ValueError("Development selection accessed test data")

    source_paths = {
        "runner": "scripts/run_ssrn_formal_protocol.py",
        "ssrn_translation": "src/lambda_mamba/models/ssrn_adapter.py",
        "conditional_adapter": "src/lambda_mamba/models/conditional_missingness_adapter.py",
        "dataset": "src/lambda_mamba/data/envi_dataset.py",
        "corruptions": "src/lambda_mamba/data/corruptions.py",
    }
    records = []
    for scene in SCENES:
        for fold in FOLDS:
            entry = splits[(scene, fold)]
            for seed in INIT_SEEDS:
                records.append({
                    "scene": entry["scene"],
                    "scene_key": scene,
                    "fold": fold,
                    "initialization_seed": seed,
                    "split_path": entry["split_path"],
                    "split_sha256": entry["split_sha256"],
                    "train_samples": entry["per_split_samples"]["train"],
                    "validation_samples": entry["per_split_samples"]["val"],
                    "test_samples_declared_not_accessed": entry["per_split_samples"]["test"],
                })
    core = {
        "protocol": PROTOCOL,
        "status": "SEALED_BEFORE_FORMAL_TRAINING",
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "formal independent CNN cross-backbone replication after validation-only development",
        "matrix": {"scenes": list(SCENES), "folds": list(FOLDS), "initialization_seeds": list(INIT_SEEDS), "runs": 27},
        "spatial_split_manifest": {
            "path": str(split_manifest.relative_to(PROJECT_ROOT)),
            "sha256": _sha256(split_manifest),
        },
        "architecture": {
            "name": "SSRN-8",
            "patch_size": PATCH_SIZE,
            "feature_dim": 24,
            "dropout": 0.5,
            "reference_repository": SSRN_REFERENCE_REPOSITORY,
            "reference_commit": SSRN_REFERENCE_COMMIT,
        },
        "b0_optimization": B0_OPTIMIZATION,
        "cma": {
            "descriptor_names": list(DESCRIPTOR_NAMES),
            "descriptor_mode": "mask_only",
            "include_wavelength": False,
            "bottleneck_dim": 16,
            "feature_dim": 24,
            "hard_clean_safe_gate": True,
            "trainable_parameters": 1097,
            "training_mixture": TRAINING_MIXTURE,
            "training_ratio_units": TRAINING_RATIO_UNITS,
            "optimization": CMA_OPTIMIZATION,
        },
        "future_test_conditions": TEST_CONDITIONS,
        "future_test_aggregation": {
            "seen": "mean(Random-30, Contiguous-20)",
            "unseen_severity": "mean(Random-10, Random-50, Contiguous-10, Contiguous-30)",
            "independent_paired_units": "nine spatial folds after averaging three initialization seeds within each fold",
        },
        "development_selection": {
            "path": str(DEVELOPMENT_RESULT),
            "sha256": _sha256(development_path),
            "selected_learning_rate": selected["learning_rate"],
            "selected_steps": selected["step"],
        },
        "source_paths": source_paths,
        "source_sha256": {name: _sha256(resolve_asset_path(PROJECT_ROOT / path)) for name, path in source_paths.items()},
        "records": records,
        "test_coordinates_materialized": False,
        "test_metrics_computed": False,
        "test_data_accessed": False,
    }
    manifest = {**core, "manifest_sha256": _canonical_hash(core)}
    _write_json_new(_protocol_path(), manifest)
    print(json.dumps({
        "status": manifest["status"],
        "manifest_sha256": manifest["manifest_sha256"],
        "runs": len(records),
        "test_data_accessed": False,
    }), flush=True)


def _train_b0(
    model: SSRN8Adapter,
    dataset,
    device: torch.device,
    seed: int,
    live_path: Path,
    identity: dict[str, Any],
) -> dict[str, Any]:
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=B0_OPTIMIZATION["learning_rate"],
        weight_decay=B0_OPTIMIZATION["weight_decay"],
    )
    loader = _loader(dataset, batch_size=B0_OPTIMIZATION["batch_size"], shuffle=True, seed=seed)
    iterator = iter(loader)
    loss_sum = 0.0
    samples = 0
    for step in range(1, B0_OPTIMIZATION["steps"] + 1):
        model.train()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite B0 loss at step {step}")
        loss.backward()
        optimizer.step()
        loss_sum += float(loss.detach()) * int(y.numel())
        samples += int(y.numel())
        if step % 200 == 0:
            live = {
                **identity,
                "status": "B0_TRAINING",
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "step": step,
                "target_step": B0_OPTIMIZATION["steps"],
                "train_loss_mean": loss_sum / samples,
                "test_data_accessed": False,
            }
            _write_json_replace(live_path, live)
            print(json.dumps({
                "status": "B0_TRAINING", "scene": identity["scene_key"],
                "fold": identity["fold"], "init_seed": seed,
                "step": step, "target_step": B0_OPTIMIZATION["steps"],
                "test_data_accessed": False,
            }), flush=True)
    return {"loss_mean": loss_sum / samples, "samples_seen": samples}


def _train_cma(
    model: ConditionalMissingnessAdapter,
    dataset,
    device: torch.device,
    seed: int,
    live_path: Path,
    identity: dict[str, Any],
) -> dict[str, Any]:
    for parameter in model.backbone.parameters():
        parameter.grad = None
    state_before = _state_sha256(model.backbone)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=CMA_OPTIMIZATION["learning_rate"],
        weight_decay=CMA_OPTIMIZATION["weight_decay"],
    )
    loader = _loader(dataset, batch_size=CMA_OPTIMIZATION["batch_size"], shuffle=True, seed=seed)
    iterator = iter(loader)
    loss_sum = corrupt_loss_sum = 0.0
    samples = corrupt_samples = 0
    gradient_checks = 0
    for step in range(1, CMA_OPTIMIZATION["steps"] + 1):
        model.train()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        wavelength = batch["wavelength_nm"].to(device, non_blocking=True)
        mask = batch["band_valid_mask"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, mask, wavelength)
        individual = nn.functional.cross_entropy(logits, y, reduction="none")
        loss = individual.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite CMA loss at step {step}")
        loss.backward()
        if any(parameter.grad is not None for parameter in model.backbone.parameters()):
            raise RuntimeError(f"Frozen B0 received a gradient at CMA step {step}")
        gradient_checks += 1
        optimizer.step()
        missing = ~mask.all(dim=1)
        loss_sum += float(individual.detach().sum())
        samples += int(y.numel())
        if torch.any(missing):
            corrupt_loss_sum += float(individual.detach()[missing].sum())
            corrupt_samples += int(missing.sum())
        if step % 100 == 0:
            live = {
                **identity,
                "status": "CMA_TRAINING",
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "step": step,
                "target_step": CMA_OPTIMIZATION["steps"],
                "train_loss_mean": loss_sum / samples,
                "corrupt_train_loss_mean": corrupt_loss_sum / corrupt_samples,
                "test_data_accessed": False,
            }
            _write_json_replace(live_path, live)
            print(json.dumps({
                "status": "CMA_TRAINING", "scene": identity["scene_key"],
                "fold": identity["fold"], "init_seed": seed,
                "step": step, "target_step": CMA_OPTIMIZATION["steps"],
                "test_data_accessed": False,
            }), flush=True)
    state_after = _state_sha256(model.backbone)
    if state_before != state_after:
        raise RuntimeError("Frozen B0 state changed during CMA training")
    return {
        "loss_mean": loss_sum / samples,
        "corrupt_loss_mean": corrupt_loss_sum / corrupt_samples,
        "samples_seen": samples,
        "corrupt_samples_seen": corrupt_samples,
        "frozen_gradient_checks_passed": gradient_checks,
        "backbone_state_sha256_before": state_before,
        "backbone_state_sha256_after": state_after,
        "backbone_state_exactly_unchanged": True,
    }


def train_one(protocol: dict[str, Any], scene_key: str, fold: int, seed: int, device: torch.device) -> dict[str, Any]:
    sealed = _record(protocol, scene_key, fold, seed)
    run_dir = _run_dir(scene_key, fold, seed)
    result_path = run_dir / "validation_result.json"
    if result_path.exists():
        result = _read_json(result_path)
        if result.get("formal_protocol_sha256") != protocol["manifest_sha256"]:
            raise ValueError(f"Existing result belongs to another protocol: {result_path}")
        print(json.dumps({
            "status": "RESUME_COMPLETE", "scene": scene_key,
            "fold": fold, "init_seed": seed, "test_data_accessed": False,
        }), flush=True)
        return result
    run_dir.mkdir(parents=True, exist_ok=True)
    live_path = run_dir / "live_status.json"
    identity = {
        "protocol": PROTOCOL,
        "formal_protocol_sha256": protocol["manifest_sha256"],
        "scene_key": scene_key,
        "fold": fold,
        "initialization_seed": seed,
        "split_path": sealed["split_path"],
        "split_sha256": sealed["split_sha256"],
    }

    config, scene = _load_scene(scene_key)
    split, split_metadata = _load_train_val_only(
        resolve_asset_path(PROJECT_ROOT / sealed["split_path"]), sealed["split_sha256"]
    )
    if len(split["train"]) != 20 * int(config["num_classes"]):
        raise ValueError(f"Unexpected train count for {scene_key}")
    if len(split["val"]) != 10 * int(config["num_classes"]):
        raise ValueError(f"Unexpected validation count for {scene_key}")
    mean, std = compute_band_statistics(scene.cube, split["train"])
    train = HyperspectralPatchDataset(
        scene, split["train"], patch_size=PATCH_SIZE, band_mean=mean, band_std=std,
        split_id=f"ssrn-formal:{scene_key}:fold-{fold}:init-{seed}:train",
    )
    validation = HyperspectralPatchDataset(
        scene, split["val"], patch_size=PATCH_SIZE, band_mean=mean, band_std=std,
        split_id=f"ssrn-formal:{scene_key}:fold-{fold}:init-{seed}:validation",
    )
    random_train = FixedGridSpectralCorruptionDataset(
        train, corruption="random_drop", severity=0.30, seed=seed
    )
    contiguous_train = FixedGridSpectralCorruptionDataset(
        train, corruption="contiguous_drop", severity=0.20, seed=seed
    )
    training_set = ConcatDataset([train] * 34 + [random_train] * 3 + [contiguous_train] * 3)
    validation_sets = {
        "clean": validation,
        "random_drop_30": FixedGridSpectralCorruptionDataset(
            validation, corruption="random_drop", severity=0.30, seed=seed
        ),
        "contiguous_drop_20": FixedGridSpectralCorruptionDataset(
            validation, corruption="contiguous_drop", severity=0.20, seed=seed
        ),
    }

    b0_path = run_dir / "ssrn_b0_step_2400.pt"
    _seed_everything(seed)
    backbone = SSRN8Adapter(
        num_bands=int(scene.cube.shape[-1]), num_classes=int(config["num_classes"]),
        patch_size=PATCH_SIZE, dropout=0.5,
    ).to(device)
    if b0_path.exists():
        b0_payload = torch.load(b0_path, map_location="cpu")
        expected = {
            "protocol": PROTOCOL,
            "formal_protocol_sha256": protocol["manifest_sha256"],
            "scene_key": scene_key,
            "fold": fold,
            "initialization_seed": seed,
            "split_sha256": sealed["split_sha256"],
            "step": B0_OPTIMIZATION["steps"],
        }
        for key, value in expected.items():
            if b0_payload.get(key) != value:
                raise ValueError(f"Existing B0 metadata mismatch for {key}: {b0_path}")
        backbone.load_state_dict(b0_payload["model"], strict=True)
        b0_training = b0_payload["training"]
        print(json.dumps({
            "status": "RESUME_B0", "scene": scene_key,
            "fold": fold, "init_seed": seed, "test_data_accessed": False,
        }), flush=True)
    else:
        print(json.dumps({
            "status": "START_B0", "scene": scene_key,
            "fold": fold, "init_seed": seed,
            "steps": B0_OPTIMIZATION["steps"], "test_data_accessed": False,
        }), flush=True)
        b0_training = _train_b0(backbone, train, device, seed, live_path, identity)
        _torch_save_new(b0_path, {
            **identity,
            "group": "SSRN_B0_clean_only",
            "step": B0_OPTIMIZATION["steps"],
            "architecture": protocol["architecture"],
            "optimization": B0_OPTIMIZATION,
            "training": b0_training,
            "model": backbone.state_dict(),
            "test_data_accessed": False,
        })

    b0_validation = {
        name: _evaluate_backbone(backbone, dataset, device, seed)
        for name, dataset in validation_sets.items()
    }
    cma = ConditionalMissingnessAdapter(
        backbone, feature_dim=24, bottleneck_dim=16, include_wavelength=False
    ).to(device)
    if cma.trainable_parameter_count() != 1097:
        raise ValueError("SSRN CMA parameter count changed")
    clean_before = _clean_audit(cma, validation, device, seed)
    if not clean_before["exact_equivalence"]:
        raise RuntimeError("Clean equivalence failed before CMA training")

    cma_path = run_dir / "ssrn_cma_step_400.pt"
    if cma_path.exists():
        cma_payload = torch.load(cma_path, map_location="cpu")
        if cma_payload.get("formal_protocol_sha256") != protocol["manifest_sha256"]:
            raise ValueError(f"Existing CMA checkpoint belongs to another protocol: {cma_path}")
        if cma_payload.get("b0_checkpoint_sha256") != _sha256(b0_path):
            raise ValueError("Existing CMA checkpoint is not paired with this B0")
        cma.adapter.load_state_dict(cma_payload["adapter_state_dict"], strict=True)
        cma.gate.load_state_dict(cma_payload["gate_state_dict"], strict=True)
        cma_training = cma_payload["training"]
        print(json.dumps({
            "status": "RESUME_CMA", "scene": scene_key,
            "fold": fold, "init_seed": seed, "test_data_accessed": False,
        }), flush=True)
    else:
        print(json.dumps({
            "status": "START_CMA", "scene": scene_key,
            "fold": fold, "init_seed": seed,
            "steps": CMA_OPTIMIZATION["steps"], "test_data_accessed": False,
        }), flush=True)
        cma_training = _train_cma(cma, training_set, device, seed, live_path, identity)
        _torch_save_new(cma_path, {
            **identity,
            "group": "SSRN_CMA_mask_only",
            "step": CMA_OPTIMIZATION["steps"],
            "b0_checkpoint_path": str(b0_path.relative_to(PROJECT_ROOT)),
            "b0_checkpoint_sha256": _sha256(b0_path),
            "cma": protocol["cma"],
            "training": cma_training,
            "adapter_state_dict": cma.adapter.state_dict(),
            "gate_state_dict": cma.gate.state_dict(),
            "test_data_accessed": False,
        })

    clean_after = _clean_audit(cma, validation, device, seed)
    if not clean_after["exact_equivalence"]:
        raise RuntimeError("Clean equivalence failed after CMA training")
    if not cma_training.get("backbone_state_exactly_unchanged", False):
        raise RuntimeError("Frozen-backbone audit did not pass")
    cma_validation = {
        name: _evaluate_cma(cma, dataset, device, seed)
        for name, dataset in validation_sets.items()
    }
    result = {
        **identity,
        "status": "COMPLETE_VALIDATION_ONLY",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "scene": scene.scene_id,
        "sensor": scene.sensor_id,
        "split_metadata": split_metadata,
        "b0_checkpoint_path": str(b0_path.relative_to(PROJECT_ROOT)),
        "b0_checkpoint_sha256": _sha256(b0_path),
        "cma_checkpoint_path": str(cma_path.relative_to(PROJECT_ROOT)),
        "cma_checkpoint_sha256": _sha256(cma_path),
        "b0_training": b0_training,
        "cma_training": cma_training,
        "b0_validation": b0_validation,
        "cma_validation": cma_validation,
        "validation_delta_oa": {
            name: cma_validation[name]["oa"] - b0_validation[name]["oa"]
            for name in validation_sets
        },
        "clean_equivalence_before_training": clean_before,
        "clean_equivalence_after_training": clean_after,
        "test_coordinates_materialized": False,
        "test_metrics_computed": False,
        "test_data_accessed": False,
    }
    _write_json_new(result_path, result)
    _write_json_replace(live_path, {
        **identity,
        "status": "COMPLETE_VALIDATION_ONLY",
        "completed_utc": result["completed_utc"],
        "test_data_accessed": False,
    })
    print(json.dumps({
        "status": "COMPLETE_RUN", "scene": scene_key,
        "fold": fold, "init_seed": seed,
        "validation_delta_oa": result["validation_delta_oa"],
        "clean_equivalence": clean_after["status"],
        "test_data_accessed": False,
    }), flush=True)
    del cma
    torch.cuda.empty_cache()
    return result


def train_matrix(scenes: list[str], folds: list[int], seeds: list[int], device: torch.device) -> None:
    protocol = _validate_protocol()
    planned = [(scene, fold, seed) for scene in scenes for fold in folds for seed in seeds]
    print(json.dumps({
        "status": "FORMAL_TRAINING_STARTED",
        "runs": len(planned),
        "scenes": scenes,
        "folds": folds,
        "seeds": seeds,
        "test_data_accessed": False,
    }), flush=True)
    completed = 0
    for scene, fold, seed in planned:
        train_one(protocol, scene, fold, seed, device)
        completed += 1
        print(json.dumps({
            "status": "MATRIX_PROGRESS",
            "completed_in_invocation": completed,
            "planned_in_invocation": len(planned),
            "test_data_accessed": False,
        }), flush=True)
    print(json.dumps({
        "status": "FORMAL_TRAINING_INVOCATION_COMPLETE",
        "runs": completed,
        "test_data_accessed": False,
    }), flush=True)


def freeze_training() -> None:
    protocol = _validate_protocol()
    records = []
    for scene in SCENES:
        for fold in FOLDS:
            for seed in INIT_SEEDS:
                result_path = _run_dir(scene, fold, seed) / "validation_result.json"
                if not result_path.is_file():
                    raise FileNotFoundError(f"Missing formal training result: {result_path}")
                result = _read_json(result_path)
                if result.get("status") != "COMPLETE_VALIDATION_ONLY":
                    raise ValueError(f"Incomplete formal run: {result_path}")
                if result.get("formal_protocol_sha256") != protocol["manifest_sha256"]:
                    raise ValueError(f"Protocol mismatch: {result_path}")
                if result.get("test_data_accessed") is not False:
                    raise ValueError(f"Training result accessed test data: {result_path}")
                if result["clean_equivalence_after_training"].get("status") != "PASS":
                    raise ValueError(f"Clean equivalence failed: {result_path}")
                b0_path = resolve_asset_path(PROJECT_ROOT / result["b0_checkpoint_path"])
                cma_path = resolve_asset_path(PROJECT_ROOT / result["cma_checkpoint_path"])
                if _sha256(b0_path) != result["b0_checkpoint_sha256"]:
                    raise ValueError(f"B0 checkpoint hash mismatch: {b0_path}")
                if _sha256(cma_path) != result["cma_checkpoint_sha256"]:
                    raise ValueError(f"CMA checkpoint hash mismatch: {cma_path}")
                records.append({
                    "scene": result["scene"],
                    "scene_key": scene,
                    "fold": fold,
                    "initialization_seed": seed,
                    "split_path": result["split_path"],
                    "split_sha256": result["split_sha256"],
                    "b0_checkpoint_path": result["b0_checkpoint_path"],
                    "b0_checkpoint_sha256": result["b0_checkpoint_sha256"],
                    "cma_checkpoint_path": result["cma_checkpoint_path"],
                    "cma_checkpoint_sha256": result["cma_checkpoint_sha256"],
                    "validation_result_path": str(result_path.relative_to(PROJECT_ROOT)),
                    "validation_result_sha256": _sha256(result_path),
                    "clean_equivalence": result["clean_equivalence_after_training"],
                })
    core = {
        "protocol": PROTOCOL,
        "status": "FROZEN_AFTER_VALIDATION_ONLY_TRAINING",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "formal_protocol": {
            "path": str(PROTOCOL_PATH),
            "sha256": _sha256(_protocol_path()),
            "manifest_sha256": protocol["manifest_sha256"],
        },
        "records": records,
        "test_conditions": TEST_CONDITIONS,
        "test_coordinates_materialized": False,
        "test_metrics_computed": False,
        "test_data_accessed": False,
    }
    manifest = {**core, "manifest_sha256": _canonical_hash(core)}
    _write_json_new(resolve_asset_path(PROJECT_ROOT / FROZEN_PATH), manifest)
    print(json.dumps({
        "status": manifest["status"],
        "records": len(records),
        "manifest_sha256": manifest["manifest_sha256"],
        "test_data_accessed": False,
    }), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("seal", "train", "freeze"), required=True)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    parser.add_argument("--folds", nargs="+", type=int, default=list(FOLDS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(INIT_SEEDS))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.phase == "seal":
        seal_protocol()
        return
    if args.phase == "freeze":
        freeze_training()
        return
    folds = sorted(set(args.folds))
    seeds = sorted(set(args.seeds))
    scenes = [scene for scene in SCENES if scene in set(args.scenes)]
    if not folds or any(fold not in FOLDS for fold in folds):
        parser.error("--folds must be a non-empty subset of 1 2 3")
    if not seeds or any(seed not in INIT_SEEDS for seed in seeds):
        parser.error(f"--seeds must be a non-empty subset of {INIT_SEEDS}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    train_matrix(scenes, folds, seeds, device)


if __name__ == "__main__":
    main()
