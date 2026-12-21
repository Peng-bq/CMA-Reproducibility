"""Train matched, frozen-backbone CMA-v1 runs for SpectralFormer B0 states.

This phase is deliberately training/validation only. Test split coordinates
are never loaded. Each run verifies the B0 checkpoint hash from the frozen
manifest, freezes the entire B0 classifier, and optimizes CMA-v1 only.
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
from lambda_mamba.models.spectralformer_adapter import (  # noqa: E402
    SpectralFormerAdapter,
    official_spectralformer_root,
)


ARCHITECTURE = {
    "mode": "CAF", "dim": 64, "depth": 5, "heads": 4, "mlp_dim": 8,
    "near_band": 3, "dropout": 0.1, "emb_dropout": 0.1,
}
B0_OPTIMIZATION = {
    "optimizer": "Adam", "batch_size": 64, "learning_rate": 5e-4,
    "weight_decay": 5e-3, "steps": 400,
}
CMA_OPTIMIZATION = {
    "optimizer": "AdamW", "batch_size": 16, "learning_rate": 1e-3,
    "weight_decay": 1e-4, "steps": 400,
}
INIT_SEEDS = (20260911, 20260912, 20260913)
SCENE_CONFIGS = {
    "hanchuan": "configs/dataset/whu_hi_hanchuan.yaml",
    "honghu": "configs/dataset/whu_hi_honghu.yaml",
    "salinas": "configs/dataset/salinas_aviris.yaml",
}
TRAINING_RATIO_UNITS = {"clean": 34, "random_drop_30": 3, "contiguous_drop_20": 3}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_json_replace(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _torch_save_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {path}")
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


def _load_train_val_split(path: Path, expected_digest: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read train/val only; no test coordinate array is materialized."""
    with np.load(path, allow_pickle=False) as archive:
        split = {name: np.asarray(archive[name], dtype=np.int64).copy() for name in ("train", "val")}
        metadata = json.loads(str(archive["metadata_json"]))
    if metadata.get("sha256") != expected_digest:
        raise ValueError(f"Split digest mismatch for {path}")
    return split, metadata


def _load_scene(config_relative: str) -> tuple[dict[str, Any], EnviScene]:
    config = yaml.safe_load((resolve_asset_path(PROJECT_ROOT / config_relative)).read_text(encoding="utf-8"))
    root = resolve_asset_path(PROJECT_ROOT / config["directory"])
    scene = EnviScene.open(
        root / config["cube_header"], root / config["cube_file"],
        root / config["label_header"], root / config["label_file"],
        scene_id=str(config["scene_id"]), sensor_id=str(config["sensor_id"]),
    )
    return config, scene


def _build_backbone(scene: EnviScene, config: dict[str, Any]) -> SpectralFormerAdapter:
    return SpectralFormerAdapter(
        num_bands=int(scene.cube.shape[-1]), patch_size=11,
        num_classes=int(config["num_classes"]), **ARCHITECTURE,
    )


def _loader(dataset, *, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
        pin_memory=True, generator=torch.Generator().manual_seed(seed), drop_last=False,
        collate_fn=collate_hyperspectral,
    )


@torch.no_grad()
def _clean_equivalence(
    model: ConditionalMissingnessAdapter, clean_dataset: HyperspectralPatchDataset, device: torch.device, seed: int
) -> dict[str, Any]:
    """Audit all validation samples before and after CMA training, never test samples."""
    model.eval()
    total = mismatches = 0
    absolute_sum = 0.0
    maximum = 0.0
    gate_max = output_norm_max = 0.0
    for batch in _loader(clean_dataset, batch_size=CMA_OPTIMIZATION["batch_size"], shuffle=False, seed=seed):
        x = batch["x"].to(device, non_blocking=True)
        wavelength = batch["wavelength_nm"].to(device, non_blocking=True)
        mask = batch["band_valid_mask"].to(device, non_blocking=True)
        base_logits = model.backbone(x)
        adapter_logits, diagnostics = model(x, mask, wavelength, return_diagnostics=True)
        difference = (base_logits - adapter_logits).abs()
        mismatches += int((base_logits.argmax(dim=1) != adapter_logits.argmax(dim=1)).sum())
        total += int(x.shape[0])
        absolute_sum += float(difference.sum())
        maximum = max(maximum, float(difference.max()))
        gate_max = max(gate_max, float(diagnostics.gate.abs().max()))
        output_norm_max = max(output_norm_max, float(diagnostics.adapter_output_norm.max()))
    return {
        "status": "PASS" if mismatches == 0 and maximum <= 1e-6 and gate_max == 0.0 and output_norm_max == 0.0 else "FAIL",
        "samples": total,
        "prediction_mismatches": mismatches,
        "prediction_mismatch_rate": mismatches / total,
        "max_abs_logit_diff": maximum,
        "mean_abs_logit_diff": absolute_sum / (total * model.backbone.num_classes),
        "gate_max": gate_max,
        "adapter_output_norm_max": output_norm_max,
        "dataset_boundary": "validation_only",
    }


def _frozen_b0_entry(scene_key: str, fold: int, init_seed: int) -> dict[str, Any]:
    path = resolve_asset_path(PROJECT_ROOT / "reports/cross_backbone/spectralformer_b0_frozen_manifest.json")
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("status") != "COMPLETE_VALIDATION_ONLY" or document.get("test_data_accessed") is not False:
        raise ValueError(f"B0 frozen manifest does not satisfy validation-only boundary: {path}")
    for entry in document.get("records", []):
        if (entry.get("scene_key"), entry.get("fold"), entry.get("initialization_seed")) == (scene_key, fold, init_seed):
            checkpoint = resolve_asset_path(PROJECT_ROOT / entry["checkpoint_path"])
            if not checkpoint.is_file() or _sha256(checkpoint) != entry.get("checkpoint_sha256"):
                raise ValueError(f"Frozen B0 checkpoint hash mismatch: {checkpoint}")
            return {**entry, "frozen_manifest_path": str(path.relative_to(PROJECT_ROOT)), "frozen_manifest_sha256": _sha256(path)}
    raise ValueError(f"No frozen B0 entry for {(scene_key, fold, init_seed)}")


def _run_directory(run_root: Path, scene_key: str, fold: int, init_seed: int) -> Path:
    return run_root / scene_key / f"fold_{fold}" / f"init_{init_seed}"


def _run_one(
    *, scene_key: str, fold: int, init_seed: int, run_root: Path, device: torch.device, preflight_only: bool
) -> dict[str, Any]:
    b0 = _frozen_b0_entry(scene_key, fold, init_seed)
    config, scene = _load_scene(SCENE_CONFIGS[scene_key])
    split_path = resolve_asset_path(PROJECT_ROOT / b0["split_path"])
    split, split_metadata = _load_train_val_split(split_path, b0["split_sha256"])
    if len(split["train"]) != 20 * int(config["num_classes"]) or len(split["val"]) != 10 * int(config["num_classes"]):
        raise ValueError(f"Unexpected train/validation count for {scene_key} fold {fold}")
    mean, std = compute_band_statistics(scene.cube, split["train"])
    train = HyperspectralPatchDataset(
        scene, split["train"], patch_size=11, band_mean=mean, band_std=std,
        split_id=f"spectralformer-cma:{scene_key}:fold-{fold}:init-{init_seed}:train",
    )
    validation = HyperspectralPatchDataset(
        scene, split["val"], patch_size=11, band_mean=mean, band_std=std,
        split_id=f"spectralformer-cma:{scene_key}:fold-{fold}:init-{init_seed}:validation",
    )
    random30 = FixedGridSpectralCorruptionDataset(train, corruption="random_drop", severity=0.30, seed=init_seed)
    contiguous20 = FixedGridSpectralCorruptionDataset(train, corruption="contiguous_drop", severity=0.20, seed=init_seed)
    training_set = ConcatDataset([train] * 34 + [random30] * 3 + [contiguous20] * 3)
    run_dir = _run_directory(run_root, scene_key, fold, init_seed)
    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists; refusing to alter it: {run_dir}")

    _seed_everything(init_seed)
    backbone = _build_backbone(scene, config)
    b0_payload = torch.load(resolve_asset_path(PROJECT_ROOT / b0["checkpoint_path"]), map_location="cpu")
    expected_b0 = {
        "group": "B0_clean_only", "scene_key": scene_key, "fold": fold,
        "initialization_seed": init_seed, "step": 400, "split_sha256": b0["split_sha256"],
        "architecture": ARCHITECTURE, "optimization": B0_OPTIMIZATION,
    }
    for key, value in expected_b0.items():
        if b0_payload.get(key) != value:
            raise ValueError(f"B0 checkpoint metadata mismatch for {key}: {b0_payload.get(key)!r} != {value!r}")
    backbone.load_state_dict(b0_payload["model"], strict=True)
    model = ConditionalMissingnessAdapter(backbone, feature_dim=64, bottleneck_dim=16, include_wavelength=True).to(device)
    if any(parameter.requires_grad for parameter in model.backbone.parameters()):
        raise RuntimeError("B0 backbone/classifier was not frozen")
    adapter_parameters = model.trainable_parameter_count()
    if adapter_parameters != 2417:
        raise ValueError(f"CMA-v1 parameter count drifted: expected 2417, got {adapter_parameters}")
    clean_before = _clean_equivalence(model, validation, device, init_seed)
    if clean_before["status"] != "PASS":
        raise RuntimeError("CMA clean path fails before training; training is forbidden")
    if preflight_only:
        return {
            "status": "PREFLIGHT_OK", "scene": scene.scene_id, "fold": fold, "initialization_seed": init_seed,
            "split_sha256": b0["split_sha256"], "adapter_trainable_parameters": adapter_parameters,
            "clean_validation_equivalence": clean_before, "test_data_accessed": False,
        }

    run_dir.mkdir(parents=True, exist_ok=False)
    source_paths = {
        "runner": resolve_asset_path(PROJECT_ROOT / "scripts/run_spectralformer_cma_protocol.py"),
        "conditional_adapter": resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/models/conditional_missingness_adapter.py"),
        "spectralformer_wrapper": resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/models/spectralformer_adapter.py"),
        "official_vit": official_spectralformer_root() / "vit_pytorch.py",
    }
    run_manifest = {
        "protocol": "spectralformer_independent_spatial_replication_v1",
        "status": "RUNNING", "group": "CMA_v1_matched_frozen_B0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scene": scene.scene_id, "scene_key": scene_key, "fold": fold, "initialization_seed": init_seed,
        "split_path": b0["split_path"], "split_sha256": b0["split_sha256"], "split_metadata": split_metadata,
        "b0_checkpoint_path": b0["checkpoint_path"], "b0_checkpoint_sha256": b0["checkpoint_sha256"],
        "b0_frozen_manifest_path": b0["frozen_manifest_path"], "b0_frozen_manifest_sha256": b0["frozen_manifest_sha256"],
        "architecture": ARCHITECTURE, "b0_optimization": B0_OPTIMIZATION,
        "cma": {
            "descriptor_names": list(DESCRIPTOR_NAMES), "descriptor_mode": "mask_wavelength",
            "bottleneck_dim": 16, "feature_dim": 64, "trainable_parameters": adapter_parameters,
            "backbone_frozen": True, "classifier_frozen": True,
            "training_ratio_units": TRAINING_RATIO_UNITS, "optimization": CMA_OPTIMIZATION,
        },
        "clean_validation_equivalence_before_training": clean_before,
        "test_data_accessed": False,
        "source_sha256": {name: _sha256(path) for name, path in source_paths.items()},
    }
    _write_json_new(run_dir / "run_manifest.json", run_manifest)
    print(json.dumps({"status": "START_RUN", "scene": scene.scene_id, "fold": fold, "init_seed": init_seed, "steps": 400, "test_data_accessed": False}), flush=True)

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=CMA_OPTIMIZATION["learning_rate"], weight_decay=CMA_OPTIMIZATION["weight_decay"],
    )
    criterion = nn.CrossEntropyLoss()
    iterator = iter(_loader(training_set, batch_size=CMA_OPTIMIZATION["batch_size"], shuffle=True, seed=init_seed))
    loss_sum = corrupt_loss_sum = 0.0
    samples = corrupt_samples = 0
    for step in range(1, CMA_OPTIMIZATION["steps"] + 1):
        model.train()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(_loader(training_set, batch_size=CMA_OPTIMIZATION["batch_size"], shuffle=True, seed=init_seed))
            batch = next(iterator)
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        wavelength = batch["wavelength_nm"].to(device, non_blocking=True)
        mask = batch["band_valid_mask"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, mask, wavelength)
        individual_loss = nn.functional.cross_entropy(logits, y, reduction="none")
        loss = individual_loss.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite CMA loss at step {step}")
        loss.backward()
        optimizer.step()
        missing = ~mask.all(dim=1)
        loss_sum += float(individual_loss.detach().sum())
        samples += int(y.numel())
        if torch.any(missing):
            corrupt_loss_sum += float(individual_loss.detach()[missing].sum())
            corrupt_samples += int(missing.sum())
        if step % 50 == 0:
            print(json.dumps({
                "status": "TRAINING", "scene": scene.scene_id, "fold": fold, "init_seed": init_seed,
                "step": step, "target_step": 400, "train_loss_mean": loss_sum / samples,
                "corrupt_train_loss_mean": corrupt_loss_sum / corrupt_samples if corrupt_samples else None,
                "corrupt_samples": corrupt_samples,
            }), flush=True)

    clean_after = _clean_equivalence(model, validation, device, init_seed)
    if clean_after["status"] != "PASS":
        raise RuntimeError("CMA clean path changed after training; refusing to save a non-clean-safe checkpoint")
    adapter_checkpoint = {
        "protocol": run_manifest["protocol"], "group": run_manifest["group"], "scene": scene.scene_id,
        "scene_key": scene_key, "fold": fold, "initialization_seed": init_seed, "step": 400,
        "split_sha256": b0["split_sha256"], "b0_checkpoint_sha256": b0["checkpoint_sha256"],
        "cma": run_manifest["cma"],
        "adapter_state_dict": model.adapter.state_dict(), "gate_state_dict": model.gate.state_dict(),
    }
    _torch_save_new(run_dir / "cma_step_400.pt", adapter_checkpoint)
    result = {
        "protocol": run_manifest["protocol"], "status": "COMPLETE_VALIDATION_ONLY", "group": run_manifest["group"],
        "completed_utc": datetime.now(timezone.utc).isoformat(), "scene": scene.scene_id, "scene_key": scene_key,
        "fold": fold, "initialization_seed": init_seed, "split_sha256": b0["split_sha256"],
        "b0_checkpoint_path": b0["checkpoint_path"], "b0_checkpoint_sha256": b0["checkpoint_sha256"],
        "cma_checkpoint": "cma_step_400.pt", "cma_trainable_parameters": adapter_parameters,
        "training": {
            "samples": samples, "corrupt_samples": corrupt_samples,
            "loss_mean": loss_sum / samples,
            "corrupt_loss_mean": corrupt_loss_sum / corrupt_samples if corrupt_samples else None,
        },
        "clean_validation_equivalence_before_training": clean_before,
        "clean_validation_equivalence_after_training": clean_after,
        "test_data_accessed": False,
    }
    _write_json_new(run_dir / "validation_result.json", result)
    run_manifest["status"] = "COMPLETE_VALIDATION_ONLY"
    run_manifest["completed_utc"] = result["completed_utc"]
    run_manifest["clean_validation_equivalence_after_training"] = clean_after
    _write_json_replace(run_dir / "run_manifest.json", run_manifest)
    print(json.dumps({"status": "COMPLETE_RUN", "scene": scene.scene_id, "fold": fold, "init_seed": init_seed, "clean_equivalence": clean_after, "test_data_accessed": False}), flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=tuple(SCENE_CONFIGS), required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--init-seeds", type=int, nargs="+", default=list(INIT_SEEDS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run-root", type=Path, default=resolve_asset_path("runs/cross_backbone/spectralformer_cma"))
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    folds, seeds = sorted(set(args.folds)), sorted(set(args.init_seeds))
    if not folds or any(fold not in {1, 2, 3} for fold in folds):
        parser.error("--folds must be a non-empty subset of 1 2 3")
    if not seeds or any(seed not in INIT_SEEDS for seed in seeds):
        parser.error(f"--init-seeds must be a non-empty subset of {INIT_SEEDS}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    run_root = args.run_root if args.run_root.is_absolute() else resolve_asset_path(PROJECT_ROOT / args.run_root)
    planned = [(fold, seed) for fold in folds for seed in seeds]
    existing = [_run_directory(run_root, args.scene, fold, seed) for fold, seed in planned if _run_directory(run_root, args.scene, fold, seed).exists()]
    if existing and not args.preflight_only:
        raise FileExistsError("Refusing to overlap existing CMA run directories:\n" + "\n".join(map(str, existing)))
    print(json.dumps({"status": "STARTED", "scene": args.scene, "folds": folds, "init_seeds": seeds, "runs": len(planned), "test_data_accessed": False}), flush=True)
    records = [_run_one(scene_key=args.scene, fold=fold, init_seed=seed, run_root=run_root, device=device, preflight_only=args.preflight_only) for fold, seed in planned]
    print(json.dumps({"status": "COMPLETE_BATCH" if not args.preflight_only else "PREFLIGHT_COMPLETE", "runs": len(records), "test_data_accessed": False}), flush=True)


if __name__ == "__main__":
    main()
