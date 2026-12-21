"""Seal and train the two final CMA confirmation arms without opening tests.

The script intentionally creates only (1) the Mask-only CMA confirmation on
the frozen SpectralFormer B0 matrix and (2) the ordinary conditional-adapter
control on the frozen CenterMamba B0 matrix.  The already sealed CenterMamba
Mask-only CMA runs are reused, never retrained.  All new adaptation runs use
4,800 steps, the fixed 85/7.5/7.5 corruption mixture, frozen backbones and
classifiers, and a bottleneck of 16.  No test coordinate or test metric is
loaded anywhere in this training program.
"""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset

import evaluate_cma_v1_spatial_replication as center_primary
import run_spectralformer_cma_protocol as spectralformer_primary
from lambda_mamba.data.corruptions import FixedGridSpectralCorruptionDataset
from lambda_mamba.data.envi_dataset import HyperspectralPatchDataset, compute_band_statistics
from lambda_mamba.models.conditional_missingness_adapter import ConditionalMissingnessAdapter
from lambda_mamba.models.ordinary_conditional_adapter import OrdinaryConditionalAdapter
from lambda_mamba.models.spectralformer_adapter import SpectralFormerAdapter, official_spectralformer_root
from run_conditional_missingness_adapter import load_legacy_checkpoint, make_datasets
from run_phase10_sensor_response import PROJECT_ROOT, load_yaml, make_loader, move_view, seed_everything
from lambda_mamba.data.splits import load_split


PROTOCOL_VERSION = "cma_final_model_confirmation_hard_gate_v1"
STEP = 4800
EXPECTED_PARAMS = 2417
ROOT = resolve_asset_path(PROJECT_ROOT / "final_model_confirmation")
SCENES = ("hanchuan", "honghu", "salinas")
FOLDS = (1, 2, 3)
INIT_SEEDS = (20260911, 20260912, 20260913)
MIXTURE = {"clean": 0.85, "random_drop_30": 0.075, "contiguous_drop_20": 0.075}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_new_text(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_new_json(path: Path, payload: dict[str, Any]) -> None:
    _write_new_text(path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _write_state(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _center_key(source: dict[str, Any]) -> tuple[str, str, int]:
    key = source["key"]
    return str(key["scene"]), str(key["fold"]), int(key["initialization"])


def _source_id(source: dict[str, Any]) -> str:
    scene, fold, initialization = _center_key(source)
    return f"{scene}__{fold}__init_{initialization}"


def _center_sources() -> list[dict[str, Any]]:
    split_manifest, _ = center_primary.verify_preregistration()
    sources = center_primary.collect_sources(split_manifest)
    if len(sources) != 27:
        raise ValueError(f"Expected 27 sealed CenterMamba sources, found {len(sources)}")
    return sources


def _spectralformer_sources() -> list[dict[str, Any]]:
    manifest_path = resolve_asset_path(PROJECT_ROOT / "reports/cross_backbone/spectralformer_b0_frozen_manifest.json")
    manifest = _read_json(manifest_path)
    if manifest.get("status") != "COMPLETE_VALIDATION_ONLY" or manifest.get("test_data_accessed") is not False:
        raise ValueError("SpectralFormer B0 source is not a sealed validation-only manifest")
    expected = {(scene, fold, seed) for scene in SCENES for fold in FOLDS for seed in INIT_SEEDS}
    indexed: dict[tuple[str, int, int], dict[str, Any]] = {}
    for item in manifest.get("records", []):
        key = (str(item.get("scene_key")), int(item.get("fold")), int(item.get("initialization_seed")))
        if key in indexed:
            raise ValueError(f"Duplicate SpectralFormer B0 source: {key}")
        indexed[key] = item
    if set(indexed) != expected:
        raise ValueError("SpectralFormer B0 matrix is not the required 3x3x3 set")
    result = []
    for key in sorted(indexed):
        item = indexed[key]
        checkpoint = resolve_asset_path(PROJECT_ROOT / str(item["checkpoint_path"]))
        if not checkpoint.is_file() or _sha256(checkpoint) != item.get("checkpoint_sha256"):
            raise ValueError(f"SpectralFormer B0 checkpoint hash mismatch: {checkpoint}")
        result.append(dict(item))
    return result


def _center_source_manifest(source: dict[str, Any]) -> dict[str, Any]:
    return center_primary.source_manifest(source)


def _sf_source_manifest(source: dict[str, Any]) -> dict[str, Any]:
    return {
        "scene_key": source["scene_key"], "scene": source["scene"], "fold": int(source["fold"]),
        "initialization_seed": int(source["initialization_seed"]), "split_path": source["split_path"],
        "split_sha256": source["split_sha256"], "b0_checkpoint_path": source["checkpoint_path"],
        "b0_checkpoint_sha256": source["checkpoint_sha256"],
    }


def _config(variant: str) -> dict[str, Any]:
    if variant not in {"spectralformer_mask_only", "centermamba_ordinary_adapter"}:
        raise ValueError(variant)
    return {
        "variant": variant,
        "adaptation_steps": STEP,
        "bottleneck_dim": 16,
        "descriptor_width": 8,
        "include_wavelength": False,
        "descriptor": "mask topology only; four wavelength slots deterministically zero",
        "training_mixture": MIXTURE,
        "backbone_frozen": True,
        "classifier_frozen": True,
        "trainable_parameters": EXPECTED_PARAMS,
        "hard_clean_safe_gate": variant == "spectralformer_mask_only",
        "test_metrics_used_before_training": False,
    }


def _manifest(center_sources: list[dict[str, Any]], sf_sources: list[dict[str, Any]]) -> dict[str, Any]:
    inputs = {
        "center_mask_only_attribution": resolve_asset_path(PROJECT_ROOT / "final_wavelength_attribution/wavelength_attribution_report.md"),
        "center_mask_only_training": resolve_asset_path(PROJECT_ROOT / "final_wavelength_attribution/wavelength_attribution_training_manifest.json"),
        "center_mask_only_evaluation_seal": resolve_asset_path(PROJECT_ROOT / "final_wavelength_attribution/sealed_evaluation_input_manifest.json"),
        "center_realistic_protocol": resolve_asset_path(PROJECT_ROOT / "final_evidence/realistic_degradation/realistic_degradation_protocol_manifest.json"),
        "spectralformer_b0_frozen_manifest": resolve_asset_path(PROJECT_ROOT / "reports/cross_backbone/spectralformer_b0_frozen_manifest.json"),
        "spectralformer_full_legacy_results": resolve_asset_path(PROJECT_ROOT / "reports/cross_backbone/spectralformer_cma_results.json"),
    }
    for path in inputs.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    code_paths = {
        "runner": Path(__file__).resolve(),
        "cma": resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/models/conditional_missingness_adapter.py"),
        "ordinary_control": resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/models/ordinary_conditional_adapter.py"),
        "spectralformer_wrapper": resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/models/spectralformer_adapter.py"),
        "official_spectralformer": official_spectralformer_root() / "vit_pytorch.py",
    }
    return {
        "protocol_version": PROTOCOL_VERSION,
        "status": "SEALED_BEFORE_FINAL_CONFIRMATION_TRAINING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "final model confirmation and hard clean-safe gate ablation after negative wavelength attribution",
        "formal_adaptation_steps": STEP,
        "test_access": {"new_test_metrics_opened": False, "training_program_constructs_test_dataset": False},
        "reused_completed_arm": {
            "name": "CenterMamba Mask-only CMA",
            "status": "REUSED; DO NOT RETRAIN",
            "sources": [_center_source_manifest(source) for source in center_sources],
            "clean_equivalence": "27/27 PASS",
        },
        "new_arms": {
            "spectralformer_mask_only": {
                "required_units": 27, "definition": _config("spectralformer_mask_only"),
                "sources": [_sf_source_manifest(source) for source in sf_sources],
                "interpretation": "final-model confirmation versus its frozen B0 only; no direct comparison to legacy 400-step Full CMA",
            },
            "centermamba_ordinary_adapter": {
                "required_units": 27, "definition": _config("centermamba_ordinary_adapter"),
                "sources": [_center_source_manifest(source) for source in center_sources],
                "interpretation": "same Mask-only descriptor and residual adapter budget as final CMA, with only the hard zero-preservation multiplier removed",
            },
        },
        "frozen_inputs": {name: {"path": str(path.relative_to(PROJECT_ROOT)), "sha256": _sha256(path)} for name, path in inputs.items()},
        "code_sha256": {name: {"path": str(path.relative_to(PROJECT_ROOT)), "sha256": _sha256(path)} for name, path in code_paths.items()},
        "statistical_unit": "spatial fold after averaging three initialization seeds",
        "forbidden": [
            "altering existing Full or Mask-only CMA checkpoints", "hyperparameter selection from test results",
            "changing split, preprocessing, corruption mixture, bottleneck, descriptor width, mask or wavelength protocol",
            "adding a new backbone, corruption family, PEFT baseline, module, loss or training strategy",
        ],
    }


def _load_manifest() -> dict[str, Any]:
    path = resolve_asset_path(ROOT / "final_model_confirmation_training_manifest.json")
    document = _read_json(path)
    claimed = document.pop("manifest_sha256", None)
    if claimed != _canonical_sha256(document):
        raise ValueError("Final confirmation manifest semantic SHA-256 mismatch")
    document["manifest_sha256"] = claimed
    if document.get("protocol_version") != PROTOCOL_VERSION or document.get("status") != "SEALED_BEFORE_FINAL_CONFIRMATION_TRAINING":
        raise ValueError("Unexpected final confirmation protocol")
    if document.get("test_access", {}).get("new_test_metrics_opened") is not False:
        raise ValueError("New test metrics were opened before training")
    for name, item in document.get("code_sha256", {}).items():
        path = resolve_asset_path(PROJECT_ROOT / item["path"])
        if _sha256(path) != item["sha256"]:
            raise ValueError(f"Code changed after protocol seal: {name}")
    return document


def _audit_center(model, dataset, config: dict[str, Any], device: torch.device, seed: int) -> dict[str, Any]:
    model.eval()
    count = mismatch = 0
    maximum = absolute_sum = gate_sum = output_sum = 0.0
    gate_max = output_max = 0.0
    for batch in make_loader(dataset, config, shuffle=False, seed=seed):
        x, wavelength, mask, _ = move_view(batch, device)
        base = model.backbone(x)
        adapted, diagnostics = model(x, mask, wavelength, return_diagnostics=True)
        difference = (base - adapted).abs()
        mismatch += int((base.argmax(dim=-1) != adapted.argmax(dim=-1)).sum().item())
        count += len(x)
        maximum = max(maximum, float(difference.max().item()))
        absolute_sum += float(difference.sum().item())
        gate_sum += float(diagnostics.gate.abs().sum().item())
        output_sum += float(diagnostics.adapter_output_norm.sum().item())
        gate_max = max(gate_max, float(diagnostics.gate.abs().max().item()))
        output_max = max(output_max, float(diagnostics.adapter_output_norm.abs().max().item()))
    return {
        "samples": count, "clean_prediction_mismatches": mismatch,
        "clean_prediction_mismatch_rate": mismatch / count, "max_clean_logit_difference": maximum,
        "mean_clean_logit_difference": absolute_sum / (count * model.backbone.num_classes),
        "clean_gate_mean": gate_sum / count, "clean_gate_max": gate_max,
        "gated_adapter_output_norm_mean": output_sum / count, "gated_adapter_output_norm_max": output_max,
        "exact_equivalence": mismatch == 0 and maximum == 0.0 and gate_max == 0.0 and output_max == 0.0,
    }


def _audit_spectralformer(model, dataset, device: torch.device, seed: int) -> dict[str, Any]:
    model.eval()
    count = mismatch = 0
    maximum = absolute_sum = gate_sum = output_sum = 0.0
    gate_max = output_max = 0.0
    for batch in spectralformer_primary._loader(dataset, batch_size=16, shuffle=False, seed=seed):
        x = batch["x"].to(device, non_blocking=True)
        wavelength = batch["wavelength_nm"].to(device, non_blocking=True)
        mask = batch["band_valid_mask"].to(device, non_blocking=True)
        base = model.backbone(x)
        adapted, diagnostics = model(x, mask, wavelength, return_diagnostics=True)
        difference = (base - adapted).abs()
        mismatch += int((base.argmax(dim=1) != adapted.argmax(dim=1)).sum().item())
        count += int(x.shape[0])
        maximum = max(maximum, float(difference.max().item()))
        absolute_sum += float(difference.sum().item())
        gate_sum += float(diagnostics.gate.abs().sum().item())
        output_sum += float(diagnostics.adapter_output_norm.sum().item())
        gate_max = max(gate_max, float(diagnostics.gate.abs().max().item()))
        output_max = max(output_max, float(diagnostics.adapter_output_norm.abs().max().item()))
    return {
        "samples": count, "clean_prediction_mismatches": mismatch,
        "clean_prediction_mismatch_rate": mismatch / count, "max_clean_logit_difference": maximum,
        "mean_clean_logit_difference": absolute_sum / (count * model.backbone.num_classes),
        "clean_gate_mean": gate_sum / count, "clean_gate_max": gate_max,
        "gated_adapter_output_norm_mean": output_sum / count, "gated_adapter_output_norm_max": output_max,
        "exact_equivalence": mismatch == 0 and maximum == 0.0 and gate_max == 0.0 and output_max == 0.0,
    }


def _center_ordinary_dir(source: dict[str, Any]) -> Path:
    scene, fold, initialization = _center_key(source)
    return resolve_asset_path(ROOT / "hard_gate_ablation/runs_ordinary_adapter") / scene / fold / f"init_{initialization}"


def _sf_mask_dir(source: dict[str, Any]) -> Path:
    return resolve_asset_path(ROOT / "mask_only/runs_spectralformer") / str(source["scene_key"]) / f"fold_{source['fold']}" / f"init_{source['initialization_seed']}"


def _torch_save_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _train_center_ordinary(source: dict[str, Any], protocol_hash: str, device: torch.device) -> dict[str, Any]:
    output = _center_ordinary_dir(source)
    if output.exists():
        raise FileExistsError(f"Refusing to alter an existing ordinary-adapter unit: {output}")
    output.mkdir(parents=True, exist_ok=False)
    key = source["key"]
    seed = int(key["initialization"])
    config = load_yaml(source["config_path"])
    data = load_yaml(source["data_path"])
    split, meta = load_split(source["split_path"], expected_digest=source["split_sha256"])
    if str(meta["sha256"]) != source["split_sha256"]:
        raise ValueError("CenterMamba split digest drift")
    seed_everything(seed)
    scene, _, _, _, clean_train, training_set, _ = make_datasets(config, data, seed, split_override=split)
    backbone, clean_payload = load_legacy_checkpoint(
        source["clean_checkpoint"], in_features=scene.cube.shape[-1], hidden_dim=64,
        num_classes=int(data["num_classes"]), expected_split_sha256=source["split_sha256"], device=device,
    )
    if int(clean_payload.get("step", -1)) != STEP:
        raise ValueError("CenterMamba frozen B0 is not the formal 4,800-step source")
    model = OrdinaryConditionalAdapter(backbone, feature_dim=64, bottleneck_dim=16, include_wavelength=False).to(device)
    parameters = model.trainable_parameter_count()
    if parameters != EXPECTED_PARAMS:
        raise ValueError(f"Ordinary-adapter parameter budget drifted: {parameters}")
    clean_before = _audit_center(model, clean_train, config, device, seed)
    unit_manifest = {
        "protocol_manifest_sha256": protocol_hash, "variant": "ordinary_conditional_adapter",
        "source": key, "frozen_b0": _center_source_manifest(source), "adaptation_steps": STEP,
        "include_wavelength": False, "bottleneck_dim": 16, "trainable_parameters": parameters,
        "training_mixture": MIXTURE, "clean_audit_before_training": clean_before,
        "test_metrics_used": False,
    }
    _write_new_json(output / "training_manifest.json", unit_manifest)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(config["train"]["learning_rate"]), weight_decay=float(config["train"]["weight_decay"]),
    )
    loader = make_loader(training_set, config, shuffle=True, seed=seed)
    iterator = iter(loader)
    loss_sum = corrupt_loss_sum = 0.0
    samples = corrupt_samples = 0
    with (output / "training_progress.jsonl").open("x", encoding="utf-8") as log:
        for step in range(1, STEP + 1):
            model.train()
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            x, wavelength, mask, y = move_view(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, mask, wavelength)
            individual = nn.functional.cross_entropy(logits, y, reduction="none")
            loss = individual.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite ordinary-adapter loss at step {step}")
            loss.backward()
            optimizer.step()
            corrupt = ~mask.all(dim=1)
            loss_sum += float(individual.detach().sum().item())
            samples += len(y)
            if torch.any(corrupt):
                corrupt_loss_sum += float(individual.detach()[corrupt].sum().item())
                corrupt_samples += int(corrupt.sum().item())
            if step % 25 == 0 or step == STEP:
                event = {"event": "training_progress", "source": key, "step": step, "target_step": STEP,
                         "train_loss_all": loss_sum / samples,
                         "train_loss_corrupt": corrupt_loss_sum / corrupt_samples if corrupt_samples else None,
                         "corrupt_samples": corrupt_samples}
                log.write(json.dumps(event, sort_keys=True) + "\n")
                log.flush()
                print(json.dumps(event), flush=True)
    clean_after = _audit_center(model, clean_train, config, device, seed)
    checkpoint = output / f"ordinary_adapter_mask_only_{STEP}.pt"
    _torch_save_new(checkpoint, {
        "model": model.state_dict(), "step": STEP, "split_sha256": source["split_sha256"],
        "descriptor_mode": "mask_only", "include_wavelength": False, "hard_clean_safe_gate": False,
        "protocol_manifest_sha256": protocol_hash, "trainable_parameters": parameters,
    })
    complete = {
        "status": "COMPLETE_ORDINARY_ADAPTER_TRAINING_NO_TEST_METRICS", "source": key,
        "protocol_manifest_sha256": protocol_hash, "checkpoint": str(checkpoint), "checkpoint_sha256": _sha256(checkpoint),
        "adaptation_steps": STEP, "trainable_parameters": parameters, "clean_audit_before_training": clean_before,
        "clean_audit_after_training": clean_after, "test_metrics_used": False,
    }
    _write_new_json(output / "training_complete.json", complete)
    del model
    torch.cuda.empty_cache()
    return complete


def _train_sf_mask(source: dict[str, Any], protocol_hash: str, device: torch.device) -> dict[str, Any]:
    output = _sf_mask_dir(source)
    if output.exists():
        raise FileExistsError(f"Refusing to alter an existing SpectralFormer Mask-only unit: {output}")
    output.mkdir(parents=True, exist_ok=False)
    scene_key, fold, seed = str(source["scene_key"]), int(source["fold"]), int(source["initialization_seed"])
    config, scene = spectralformer_primary._load_scene(spectralformer_primary.SCENE_CONFIGS[scene_key])
    split_path = resolve_asset_path(PROJECT_ROOT / source["split_path"])
    split, split_metadata = spectralformer_primary._load_train_val_split(split_path, source["split_sha256"])
    if len(split["train"]) != 20 * int(config["num_classes"]) or len(split["val"]) != 10 * int(config["num_classes"]):
        raise ValueError(f"Unexpected SpectralFormer train/validation cardinality: {scene_key}, fold {fold}")
    mean, std = compute_band_statistics(scene.cube, split["train"])
    train = HyperspectralPatchDataset(scene, split["train"], patch_size=11, band_mean=mean, band_std=std,
        split_id=f"final-sf-mask-only:{scene_key}:fold-{fold}:init-{seed}:train")
    validation = HyperspectralPatchDataset(scene, split["val"], patch_size=11, band_mean=mean, band_std=std,
        split_id=f"final-sf-mask-only:{scene_key}:fold-{fold}:init-{seed}:validation")
    random30 = FixedGridSpectralCorruptionDataset(train, corruption="random_drop", severity=0.30, seed=seed)
    contiguous20 = FixedGridSpectralCorruptionDataset(train, corruption="contiguous_drop", severity=0.20, seed=seed)
    training_set = ConcatDataset([train] * 34 + [random30] * 3 + [contiguous20] * 3)
    spectralformer_primary._seed_everything(seed)
    backbone = SpectralFormerAdapter(num_bands=int(scene.cube.shape[-1]), patch_size=11,
        num_classes=int(config["num_classes"]), **spectralformer_primary.ARCHITECTURE)
    b0_payload = torch.load(resolve_asset_path(PROJECT_ROOT / source["checkpoint_path"]), map_location="cpu")
    expected = {"group": "B0_clean_only", "scene_key": scene_key, "fold": fold,
                "initialization_seed": seed, "step": 400, "split_sha256": source["split_sha256"],
                "architecture": spectralformer_primary.ARCHITECTURE,
                "optimization": spectralformer_primary.B0_OPTIMIZATION}
    for name, value in expected.items():
        if b0_payload.get(name) != value:
            raise ValueError(f"SpectralFormer B0 metadata mismatch for {name}")
    backbone.load_state_dict(b0_payload["model"], strict=True)
    model = ConditionalMissingnessAdapter(backbone, feature_dim=64, bottleneck_dim=16, include_wavelength=False).to(device)
    parameters = model.trainable_parameter_count()
    if parameters != EXPECTED_PARAMS:
        raise ValueError(f"SpectralFormer Mask-only parameter budget drifted: {parameters}")
    clean_before = _audit_spectralformer(model, validation, device, seed)
    if not clean_before["exact_equivalence"]:
        raise RuntimeError("SpectralFormer Mask-only is not clean-safe before training")
    unit_manifest = {
        "protocol_manifest_sha256": protocol_hash, "variant": "spectralformer_mask_only_cma",
        "source": _sf_source_manifest(source), "split_metadata": split_metadata,
        "adaptation_steps": STEP, "include_wavelength": False, "bottleneck_dim": 16,
        "trainable_parameters": parameters, "training_mixture": MIXTURE,
        "clean_validation_before_training": clean_before, "test_metrics_used": False,
    }
    _write_new_json(output / "training_manifest.json", unit_manifest)
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-3, weight_decay=1e-4)
    iterator = iter(spectralformer_primary._loader(training_set, batch_size=16, shuffle=True, seed=seed))
    loss_sum = corrupt_loss_sum = 0.0
    samples = corrupt_samples = 0
    with (output / "training_progress.jsonl").open("x", encoding="utf-8") as log:
        for step in range(1, STEP + 1):
            model.train()
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(spectralformer_primary._loader(training_set, batch_size=16, shuffle=True, seed=seed))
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
                raise FloatingPointError(f"Non-finite SpectralFormer Mask-only loss at step {step}")
            loss.backward()
            optimizer.step()
            corrupt = ~mask.all(dim=1)
            loss_sum += float(individual.detach().sum().item())
            samples += int(y.numel())
            if torch.any(corrupt):
                corrupt_loss_sum += float(individual.detach()[corrupt].sum().item())
                corrupt_samples += int(corrupt.sum().item())
            if step % 25 == 0 or step == STEP:
                event = {"event": "training_progress", "scene": scene.scene_id, "fold": fold, "initialization": seed,
                         "step": step, "target_step": STEP, "train_loss_all": loss_sum / samples,
                         "train_loss_corrupt": corrupt_loss_sum / corrupt_samples if corrupt_samples else None,
                         "corrupt_samples": corrupt_samples}
                log.write(json.dumps(event, sort_keys=True) + "\n")
                log.flush()
                print(json.dumps(event), flush=True)
    clean_after = _audit_spectralformer(model, validation, device, seed)
    if not clean_after["exact_equivalence"]:
        raise RuntimeError("SpectralFormer Mask-only violated clean safety after training")
    checkpoint = output / f"spectralformer_mask_only_cma_{STEP}.pt"
    _torch_save_new(checkpoint, {
        "model": model.state_dict(), "step": STEP, "split_sha256": source["split_sha256"],
        "descriptor_mode": "mask_only", "include_wavelength": False, "hard_clean_safe_gate": True,
        "protocol_manifest_sha256": protocol_hash, "trainable_parameters": parameters,
    })
    complete = {
        "status": "COMPLETE_SPECTRALFORMER_MASK_ONLY_TRAINING_NO_TEST_METRICS", "source": _sf_source_manifest(source),
        "protocol_manifest_sha256": protocol_hash, "checkpoint": str(checkpoint), "checkpoint_sha256": _sha256(checkpoint),
        "adaptation_steps": STEP, "trainable_parameters": parameters, "clean_validation_before_training": clean_before,
        "clean_validation_after_training": clean_after, "test_metrics_used": False,
    }
    _write_new_json(output / "training_complete.json", complete)
    del model
    torch.cuda.empty_cache()
    return complete


def _state_path(arm: str) -> Path:
    return resolve_asset_path(ROOT / ({"spectralformer_mask_only": "mask_only/spectralformer_mask_only_training_state.json",
                    "centermamba_ordinary_adapter": "hard_gate_ablation/ordinary_adapter_training_state.json"}[arm]))


def _unit_complete(path: Path, expected_status: str, source: dict[str, Any], protocol_hash: str, arm: str) -> dict[str, Any]:
    complete_path = path / "training_complete.json"
    if not complete_path.is_file():
        raise FileNotFoundError(complete_path)
    complete = _read_json(complete_path)
    if complete.get("status") != expected_status or complete.get("protocol_manifest_sha256") != protocol_hash:
        raise ValueError(f"Completed {arm} unit has incompatible protocol: {path}")
    checkpoint = resolve_asset_path(complete["checkpoint"])
    if not checkpoint.is_file() or _sha256(checkpoint) != complete.get("checkpoint_sha256"):
        raise ValueError(f"Completed {arm} checkpoint hash mismatch: {checkpoint}")
    return complete


def _train_arm(arm: str) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Final confirmation training requires CUDA")
    manifest = _load_manifest()
    if arm == "centermamba_ordinary_adapter":
        sources, directory, status, trainer = _center_sources(), _center_ordinary_dir, "COMPLETE_ORDINARY_ADAPTER_TRAINING_NO_TEST_METRICS", _train_center_ordinary
    elif arm == "spectralformer_mask_only":
        sources, directory, status, trainer = _spectralformer_sources(), _sf_mask_dir, "COMPLETE_SPECTRALFORMER_MASK_ONLY_TRAINING_NO_TEST_METRICS", _train_sf_mask
    else:
        raise ValueError(arm)
    state_path = _state_path(arm)
    state = _read_json(state_path)
    if state.get("protocol_manifest_sha256") != manifest["manifest_sha256"] or state.get("test_metrics_used") is not False:
        raise ValueError(f"{arm} state violates the sealed no-test protocol")
    done = {(str(item["scene"]), int(item["fold"]), int(item["initialization"])) for item in state.get("completed_units", [])}
    for index, source in enumerate(sources, start=1):
        if arm == "centermamba_ordinary_adapter":
            scene, fold_name, initialization = _center_key(source)
            fold = int(str(fold_name).rsplit("_", 1)[1])
        else:
            scene, fold, initialization = str(source["scene_key"]), int(source["fold"]), int(source["initialization_seed"])
        key = (scene, fold, initialization)
        output = directory(source)
        if key in done:
            _unit_complete(output, status, source, manifest["manifest_sha256"], arm)
            continue
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite incomplete {arm} unit: {output}")
        print(json.dumps({"event": "unit_start", "arm": arm, "index": index, "total": len(sources),
                          "scene": scene, "fold": fold, "initialization": initialization}), flush=True)
        complete = trainer(source, manifest["manifest_sha256"], torch.device("cuda"))
        state.setdefault("completed_units", []).append({"scene": scene, "fold": fold, "initialization": initialization,
                                                           "checkpoint_sha256": complete["checkpoint_sha256"]})
        state["status"] = "TRAINING_IN_PROGRESS"
        _write_state(state_path, state)
        print(json.dumps({"event": "unit_complete", "arm": arm, "index": index, "total": len(sources),
                          "scene": scene, "fold": fold, "initialization": initialization}), flush=True)
    if len(state.get("completed_units", [])) != 27:
        raise RuntimeError(f"{arm} matrix incomplete")
    state["status"] = "TRAINING_COMPLETE_TEST_NOT_OPENED"
    _write_state(state_path, state)
    print(json.dumps({"status": state["status"], "arm": arm, "units": 27, "test_metrics_used": False}, indent=2))


def initialize() -> None:
    if ROOT.exists():
        raise FileExistsError(f"Final model-confirmation directory already exists: {ROOT}")
    center_sources, sf_sources = _center_sources(), _spectralformer_sources()
    ROOT.mkdir(parents=True, exist_ok=False)
    for arm in ("spectralformer_mask_only", "centermamba_ordinary_adapter"):
        cfg = _config(arm)
        path = resolve_asset_path(ROOT / ("mask_only/configs/spectralformer_mask_only.json" if arm == "spectralformer_mask_only" else "hard_gate_ablation/configs/ordinary_adapter_mask_only.json"))
        _write_new_text(path, json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    manifest = _manifest(center_sources, sf_sources)
    manifest["config_sha256"] = {
        "spectralformer_mask_only": _sha256(resolve_asset_path(ROOT / "mask_only/configs/spectralformer_mask_only.json")),
        "centermamba_ordinary_adapter": _sha256(resolve_asset_path(ROOT / "hard_gate_ablation/configs/ordinary_adapter_mask_only.json")),
    }
    manifest["manifest_sha256"] = _canonical_sha256(manifest)
    _write_new_json(resolve_asset_path(ROOT / "final_model_confirmation_training_manifest.json"), manifest)
    _write_new_text(resolve_asset_path(ROOT / "final_model_confirmation_training_manifest.md"), "\n".join([
        "# CMA Final Model Confirmation and Hard-Gate Ablation: Training Seal", "",
        f"Protocol: `{PROTOCOL_VERSION}`", f"Semantic SHA-256: `{manifest['manifest_sha256']}`", "",
        "This seal reuses the completed 4,800-step CenterMamba Mask-only arm.  It trains only two new 27-unit arms:",
        "1. SpectralFormer Mask-only CMA final-model confirmation; 2. CenterMamba ordinary conditional-adapter hard-gate control.",
        "All new adaptation runs use 4,800 steps, bottleneck 16, fixed 85% clean / 7.5% Random-30 / 7.5% Contiguous-20 mixing, and frozen B0 backbones/classifiers.",
        "No test coordinate, test patch, test label or new test metric is read by this training program.",
        "The legacy SpectralFormer Full-CMA run used 400 adaptation steps and is not used for a confounded Full-vs-Mask-only descriptor comparison.", "",
    ]))
    for arm in ("spectralformer_mask_only", "centermamba_ordinary_adapter"):
        _write_new_json(_state_path(arm), {"protocol_manifest_sha256": manifest["manifest_sha256"], "test_metrics_used": False,
                                            "completed_units": [], "status": "READY_FOR_TRAINING"})
    print(json.dumps({"status": "SEALED_READY_FOR_TRAINING", "protocol_sha256": manifest["manifest_sha256"],
                      "new_units": {"spectralformer_mask_only": 27, "centermamba_ordinary_adapter": 27},
                      "test_metrics_used": False}, indent=2))


def preflight() -> None:
    manifest = _load_manifest()
    center_sources, sf_sources = _center_sources(), _spectralformer_sources()
    if [_center_source_manifest(item) for item in center_sources] != manifest["reused_completed_arm"]["sources"]:
        raise ValueError("Reused CenterMamba Mask-only source set drifted")
    if [_sf_source_manifest(item) for item in sf_sources] != manifest["new_arms"]["spectralformer_mask_only"]["sources"]:
        raise ValueError("SpectralFormer B0 source set drifted")
    for arm in ("spectralformer_mask_only", "centermamba_ordinary_adapter"):
        state = _read_json(_state_path(arm))
        if state.get("protocol_manifest_sha256") != manifest["manifest_sha256"] or state.get("test_metrics_used") is not False:
            raise ValueError(f"Preflight state mismatch: {arm}")
    print(json.dumps({"status": "PREFLIGHT_PASS_NO_TEST_ACCESS", "protocol_sha256": manifest["manifest_sha256"],
                      "center_sources": len(center_sources), "spectralformer_sources": len(sf_sources),
                      "adaptation_steps": STEP, "expected_parameters": EXPECTED_PARAMS}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialize", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--train", choices=("spectralformer_mask_only", "centermamba_ordinary_adapter"))
    args = parser.parse_args()
    if sum((args.initialize, args.preflight_only, args.train is not None)) != 1:
        parser.error("Choose exactly one of --initialize, --preflight-only, or --train ARM")
    if args.initialize:
        initialize()
    elif args.preflight_only:
        preflight()
    else:
        _train_arm(str(args.train))


if __name__ == "__main__":
    main()
