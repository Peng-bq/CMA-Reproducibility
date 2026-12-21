"""Evaluate the final CMA confirmation only after both no-test matrices seal.

It creates a new immutable evaluation manifest before any newly trained arm
opens a test split.  The evaluator reports the final Mask-only confirmation,
the focused hard-gate control, and the final claim/freeze decision.  Statistical
inference uses nine spatial folds after averaging three initializations.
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
from typing import Any

import numpy as np
import torch

import evaluate_cma_v1_spatial_replication as center_primary
import evaluate_final_wavelength_attribution as prior_mask
import evaluate_realistic_degradation_protocol as realistic
import evaluate_spectralformer_cma_test as spectral_test
import run_final_model_confirmation_training as training
import run_final_hard_gate_ordinary_v2 as ordinary_recovery
from lambda_mamba.data.corruptions import FixedGridSpectralCorruptionDataset
from lambda_mamba.data.envi_dataset import HyperspectralPatchDataset, compute_band_statistics
from lambda_mamba.models.conditional_missingness_adapter import ConditionalMissingnessAdapter
from lambda_mamba.models.ordinary_conditional_adapter import OrdinaryConditionalAdapter
from lambda_mamba.models.spectralformer_adapter import SpectralFormerAdapter
from run_conditional_missingness_adapter import evaluate_adapter, evaluate_base, load_legacy_checkpoint
from run_phase10_sensor_response import make_loader, move_view, seed_everything


ROOT = training.ROOT
STEP = training.STEP
PROTOCOL_VERSION = training.PROTOCOL_VERSION
BOOTSTRAP_SEED = 20260916
RESAMPLES = 10_000
CENTER_STATE = ordinary_recovery.ROOT / "training_state.json"
SF_STATE = resolve_asset_path(ROOT / "mask_only/spectralformer_mask_only_training_state.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_new_json(path: Path, item: dict[str, Any]) -> None:
    _write_new(path, json.dumps(item, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _write_state(path: Path, item: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(item, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _center_sources() -> list[dict[str, Any]]:
    _, sources = training._load_manifest(), training._center_sources()
    return sources


def _sf_sources() -> list[dict[str, Any]]:
    return training._spectralformer_sources()


def _center_id(source: dict[str, Any]) -> str:
    key = source["key"]
    return f"{key['scene']}__{key['fold']}__init_{key['initialization']}"


def _sf_id(source: dict[str, Any]) -> str:
    return f"{source['scene_key']}__fold_{source['fold']}__init_{source['initialization_seed']}"


def _center_ordinary_checkpoint(source: dict[str, Any]) -> Path:
    return ordinary_recovery._directory(source) / f"ordinary_adapter_mask_only_{STEP}.pt"


def _sf_mask_checkpoint(source: dict[str, Any]) -> Path:
    return training._sf_mask_dir(source) / f"spectralformer_mask_only_cma_{STEP}.pt"


def _validate_complete_training() -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    main_manifest, recovery_manifest = training._load_manifest(), ordinary_recovery._load_manifest()
    sf_state = _read(SF_STATE)
    if sf_state.get("protocol_manifest_sha256") != main_manifest["manifest_sha256"] or sf_state.get("test_metrics_used") is not False:
        raise ValueError("SpectralFormer Mask-only state does not preserve the no-test boundary")
    if sf_state.get("status") != "TRAINING_COMPLETE_TEST_NOT_OPENED" or len(sf_state.get("completed_units", [])) != 27:
        raise ValueError("SpectralFormer Mask-only is not a complete 27-unit training matrix")
    ordinary_state = _read(CENTER_STATE)
    if ordinary_state.get("protocol_manifest_sha256") != recovery_manifest["manifest_sha256"] or ordinary_state.get("test_metrics_used") is not False:
        raise ValueError("Ordinary-adapter recovery state does not preserve the no-test boundary")
    if ordinary_state.get("status") != "ORDINARY_ADAPTER_RECOVERY_TRAINING_COMPLETE_TEST_NOT_OPENED" or len(ordinary_state.get("completed_units", [])) != 27:
        raise ValueError("Ordinary-adapter recovery is not a complete 27-unit training matrix")
    center, sf = _center_sources(), _sf_sources()
    for source in center:
        folder = ordinary_recovery._directory(source)
        complete = _read(folder / "training_complete.json")
        checkpoint = _center_ordinary_checkpoint(source)
        if complete.get("status") != "COMPLETE_ORDINARY_ADAPTER_RECOVERY_TRAINING_NO_TEST_METRICS" or complete.get("test_metrics_used") is not False:
            raise ValueError(f"Invalid ordinary training output: {folder}")
        if complete.get("protocol_manifest_sha256") != recovery_manifest["manifest_sha256"] or _sha256(checkpoint) != complete.get("checkpoint_sha256"):
            raise ValueError(f"Ordinary checkpoint hash mismatch: {checkpoint}")
    for source in sf:
        folder = training._sf_mask_dir(source)
        complete = _read(folder / "training_complete.json")
        checkpoint = _sf_mask_checkpoint(source)
        if complete.get("status") != "COMPLETE_SPECTRALFORMER_MASK_ONLY_TRAINING_NO_TEST_METRICS" or complete.get("test_metrics_used") is not False:
            raise ValueError(f"Invalid SpectralFormer Mask-only training output: {folder}")
        if complete.get("protocol_manifest_sha256") != main_manifest["manifest_sha256"] or _sha256(checkpoint) != complete.get("checkpoint_sha256"):
            raise ValueError(f"SpectralFormer Mask-only checkpoint hash mismatch: {checkpoint}")
    prior_mask.validate_training()
    combined = {"main_training_manifest_sha256": main_manifest["manifest_sha256"], "ordinary_recovery_manifest_sha256": recovery_manifest["manifest_sha256"]}
    return {"manifest_sha256": _canonical(combined), **combined}, center, sf


def _evaluation_manifest(manifest: dict[str, Any], center: list[dict[str, Any]], sf: list[dict[str, Any]]) -> dict[str, Any]:
    code = {
        "evaluator": Path(__file__).resolve(),
        "training_runner": resolve_asset_path(training.__file__).resolve(),
        "cma": training.PROJECT_ROOT / "src/lambda_mamba/models/conditional_missingness_adapter.py",
        "ordinary_control": training.PROJECT_ROOT / "src/lambda_mamba/models/ordinary_conditional_adapter.py",
        "center_primary": training.PROJECT_ROOT / "scripts/evaluate_cma_v1_spatial_replication.py",
        "realistic": training.PROJECT_ROOT / "scripts/evaluate_realistic_degradation_protocol.py",
        "spectralformer_test": training.PROJECT_ROOT / "scripts/evaluate_spectralformer_cma_test.py",
        "ordinary_recovery_runner": resolve_asset_path(ordinary_recovery.__file__).resolve(),
    }
    protocol = training.PROJECT_ROOT / "final_evidence/realistic_degradation/realistic_degradation_protocol_manifest.json"
    center_records = []
    for source in center:
        _, d0, _ = prior_mask.d0_paths(source)
        ordinary = _center_ordinary_checkpoint(source)
        center_records.append({
            "key": source["key"], "split_sha256": source["split_sha256"],
            "b0_checkpoint": {"path": str(resolve_asset_path(source["clean_checkpoint"]).relative_to(training.PROJECT_ROOT)), "sha256": _sha256(resolve_asset_path(source["clean_checkpoint"]))},
            "mask_only_checkpoint": {"path": str(d0.relative_to(training.PROJECT_ROOT)), "sha256": _sha256(d0)},
            "ordinary_checkpoint": {"path": str(ordinary.relative_to(training.PROJECT_ROOT)), "sha256": _sha256(ordinary)},
        })
    sf_records = []
    for source in sf:
        d0 = _sf_mask_checkpoint(source)
        sf_records.append({
            "scene_key": source["scene_key"], "fold": int(source["fold"]), "initialization_seed": int(source["initialization_seed"]),
            "split_path": source["split_path"], "split_sha256": source["split_sha256"],
            "b0_checkpoint": {"path": source["checkpoint_path"], "sha256": source["checkpoint_sha256"]},
            "mask_only_checkpoint": {"path": str(d0.relative_to(training.PROJECT_ROOT)), "sha256": _sha256(d0)},
        })
    return {
        "status": "SEALED_BEFORE_FINAL_CONFIRMATION_TEST_EVALUATION",
        "created_utc": datetime.now(timezone.utc).isoformat(), "protocol_version": PROTOCOL_VERSION,
        "training_manifest_sha256": manifest["manifest_sha256"], "test_metrics_opened": False,
        "inference_unit": "spatial fold after averaging three initialization seeds",
        "realistic_protocol": {"path": str(protocol.relative_to(training.PROJECT_ROOT)), "sha256": _sha256(protocol), "required_manifest_sha256": "05e01ba29525f5f0d690a42123bfe4ca9ffa82604b988f92816ec028a3d364bc"},
        "center_records": center_records, "spectralformer_records": sf_records,
        "code_sha256": {name: {"path": str(path.relative_to(training.PROJECT_ROOT)), "sha256": _sha256(path)} for name, path in code.items()},
        "conditions": {
            "center_controlled": ["clean", "random_drop_30", "contiguous_drop_20", "random_drop_10", "random_drop_50", "contiguous_drop_10", "contiguous_drop_30"],
            "center_realistic": "five sealed realistic conditions; family aggregation is equal over absorption-related, spectral-edge and irregular sensor-style",
            "spectralformer": ["clean", "random_drop_30", "contiguous_drop_20", "random_drop_10", "random_drop_50", "contiguous_drop_10", "contiguous_drop_30"],
        },
    }


def _validate_evaluation_manifest(path: Path) -> dict[str, Any]:
    document = _read(path)
    if document.get("status") != "SEALED_BEFORE_FINAL_CONFIRMATION_TEST_EVALUATION":
        raise ValueError("Final confirmation evaluation is not sealed")
    for name, item in document.get("code_sha256", {}).items():
        target = training.PROJECT_ROOT / item["path"]
        if _sha256(target) != item["sha256"]:
            raise ValueError(f"Evaluator implementation changed after seal: {name}")
    protocol = training.PROJECT_ROOT / document["realistic_protocol"]["path"]
    if _sha256(protocol) != document["realistic_protocol"]["sha256"]:
        raise ValueError("Realistic protocol changed after evaluation seal")
    loaded, _ = realistic.validate_protocol(protocol)
    if loaded.get("manifest_sha256") != document["realistic_protocol"]["required_manifest_sha256"]:
        raise ValueError("Unexpected realistic protocol semantic hash")
    return document


@torch.no_grad()
def _center_clean_audit(model, dataset, config: dict[str, Any], device: torch.device, seed: int) -> dict[str, Any]:
    model.eval()
    total = mismatches = 0
    diff_sum = maximum = gate_sum = gate_max = output_sum = output_max = 0.0
    for batch in make_loader(dataset, config, shuffle=False, seed=seed):
        x, wavelength, mask, _ = move_view(batch, device)
        base = model.backbone(x)
        logits, diagnostics = model(x, mask, wavelength, return_diagnostics=True)
        diff = (base - logits).abs()
        total += len(x)
        mismatches += int((base.argmax(dim=-1) != logits.argmax(dim=-1)).sum().item())
        diff_sum += float(diff.sum().item())
        maximum = max(maximum, float(diff.max().item()))
        gate_sum += float(diagnostics.gate.abs().sum().item())
        gate_max = max(gate_max, float(diagnostics.gate.abs().max().item()))
        output_sum += float(diagnostics.adapter_output_norm.sum().item())
        output_max = max(output_max, float(diagnostics.adapter_output_norm.abs().max().item()))
    return {"samples": total, "prediction_mismatches": mismatches, "prediction_mismatch_rate": mismatches / total,
            "max_clean_logit_difference": maximum, "mean_clean_logit_difference": diff_sum / (total * model.backbone.num_classes),
            "clean_gate_mean": gate_sum / total, "clean_gate_max": gate_max,
            "gated_adapter_output_norm_mean": output_sum / total, "gated_adapter_output_norm_max": output_max,
            "exact_equivalence": mismatches == 0 and maximum == 0.0 and gate_max == 0.0 and output_max == 0.0}


def _load_center_models(source: dict[str, Any], clean, device: torch.device):
    classes = int(source["data"]["num_classes"])
    bands = int(clean[0]["x"].shape[0])
    base, _ = load_legacy_checkpoint(source["clean_checkpoint"], in_features=bands, hidden_dim=64, num_classes=classes,
                                     expected_split_sha256=source["split_sha256"], device=device)
    mask = prior_mask.load_mask_only(source, clean, device)
    back, _ = load_legacy_checkpoint(source["clean_checkpoint"], in_features=bands, hidden_dim=64, num_classes=classes,
                                     expected_split_sha256=source["split_sha256"], device=device)
    ordinary = OrdinaryConditionalAdapter(back, feature_dim=64, bottleneck_dim=16, include_wavelength=False).to(device)
    payload = torch.load(_center_ordinary_checkpoint(source), map_location="cpu")
    if payload.get("split_sha256") != source["split_sha256"] or payload.get("step") != STEP or payload.get("hard_clean_safe_gate") is not False:
        raise ValueError("Ordinary-adapter checkpoint metadata mismatch")
    ordinary.load_state_dict(payload["model"], strict=True)
    if mask.trainable_parameter_count() != training.EXPECTED_PARAMS or ordinary.trainable_parameter_count() != training.EXPECTED_PARAMS:
        raise ValueError("Center model parameter-budget drift")
    return base, mask, ordinary


def _center_record(source: dict[str, Any], masks: dict[tuple[str, str], dict[str, Any]], device: torch.device) -> dict[str, Any]:
    zero, _, _ = center_primary.make_test_datasets(source)
    clean = zero["clean"]
    config = center_primary.load_yaml(source["config_path"])
    seed, classes = int(source["key"]["initialization"]), int(source["data"]["num_classes"])
    seed_everything(seed)
    base, mask, ordinary = _load_center_models(source, clean, device)
    audits = {"mask_only": _center_clean_audit(mask, clean, config, device, seed),
              "ordinary_adapter": _center_clean_audit(ordinary, clean, config, device, seed)}
    if not audits["mask_only"]["exact_equivalence"]:
        raise RuntimeError(f"Final Mask-only clean-equivalence failure: {_center_id(source)}")
    conditions: dict[str, Any] = {}
    datasets: dict[str, Any] = {name: zero[name] for name in ("clean", "random_drop_30", "contiguous_drop_20", "random_drop_10", "random_drop_50", "contiguous_drop_10", "contiguous_drop_30")}
    for name, dataset in datasets.items():
        conditions[name] = {"domain": "controlled", "family": "clean" if name == "clean" else ("seen" if name in {"random_drop_30", "contiguous_drop_20"} else "unseen_severity"),
                            "b0": evaluate_base(base, dataset, config, device, classes, seed),
                            "mask_only": evaluate_adapter(mask, dataset, config, device, classes, seed),
                            "ordinary_adapter": evaluate_adapter(ordinary, dataset, config, device, classes, seed)}
    for item in realistic.condition_records_for_source(source, masks):
        name = str(item["degradation_condition"])
        dataset = realistic.FixedWavelengthMaskDataset(clean, item["masked_band_indices_0_based"], name)
        conditions[name] = {"domain": "realistic", "family": realistic.analysis_family(item), "actual_missing_ratio": item["actual_missing_ratio"],
                            "b0": evaluate_base(base, dataset, config, device, classes, seed),
                            "mask_only": evaluate_adapter(mask, dataset, config, device, classes, seed),
                            "ordinary_adapter": evaluate_adapter(ordinary, dataset, config, device, classes, seed)}
    del base, mask, ordinary
    torch.cuda.empty_cache()
    return {"key": source["key"], "split_sha256": source["split_sha256"], "test_samples": len(clean), "clean_audits": audits, "conditions": conditions}


@torch.no_grad()
def _sf_eval_pair(model, dataset, device: torch.device, classes: int, clean: bool) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    truth: list[np.ndarray] = []
    results = {"b0": [], "mask_only": []}
    loss = {"b0": 0.0, "mask_only": 0.0}
    total = mismatch = 0
    diff_sum = maximum = gate_sum = gate_max = output_sum = output_max = 0.0
    model.eval()
    for batch in spectral_test._loader(dataset):
        x = batch["x"].to(device, non_blocking=True); y = batch["y"].to(device, non_blocking=True)
        wavelength = batch["wavelength_nm"].to(device, non_blocking=True); mask = batch["band_valid_mask"].to(device, non_blocking=True)
        b0_logits = model.backbone(x); cma_logits, diag = model(x, mask, wavelength, return_diagnostics=True)
        truth.append(y.cpu().numpy()); results["b0"].append(b0_logits.argmax(1).cpu().numpy()); results["mask_only"].append(cma_logits.argmax(1).cpu().numpy())
        loss["b0"] += float(torch.nn.functional.cross_entropy(b0_logits, y, reduction="sum")); loss["mask_only"] += float(torch.nn.functional.cross_entropy(cma_logits, y, reduction="sum"))
        total += int(y.numel())
        if clean:
            diff = (b0_logits - cma_logits).abs(); mismatch += int((b0_logits.argmax(1) != cma_logits.argmax(1)).sum().item())
            diff_sum += float(diff.sum().item()); maximum = max(maximum, float(diff.max().item()))
            gate_sum += float(diag.gate.abs().sum().item()); gate_max = max(gate_max, float(diag.gate.abs().max().item()))
            output_sum += float(diag.adapter_output_norm.sum().item()); output_max = max(output_max, float(diag.adapter_output_norm.abs().max().item()))
    label = np.concatenate(truth)
    def metric(name: str) -> dict[str, float]:
        return {"oa": float((np.concatenate(results[name]) == label).mean()), "loss": loss[name] / total, "samples": total}
    audit = None
    if clean:
        audit = {"samples": total, "prediction_mismatches": mismatch, "prediction_mismatch_rate": mismatch / total,
                 "max_clean_logit_difference": maximum, "mean_clean_logit_difference": diff_sum / (total * classes),
                 "clean_gate_mean": gate_sum / total, "clean_gate_max": gate_max,
                 "gated_adapter_output_norm_mean": output_sum / total, "gated_adapter_output_norm_max": output_max,
                 "exact_equivalence": mismatch == 0 and maximum == 0.0 and gate_max == 0.0 and output_max == 0.0}
    return metric("b0"), metric("mask_only"), audit


def _sf_record(source: dict[str, Any], device: torch.device) -> dict[str, Any]:
    scene_key, fold, seed = str(source["scene_key"]), int(source["fold"]), int(source["initialization_seed"])
    config, scene = spectral_test._load_scene(spectral_test.SCENE_CONFIGS[scene_key])
    split = spectral_test._load_train_test_split(training.PROJECT_ROOT / source["split_path"], source["split_sha256"])
    mean, std = compute_band_statistics(scene.cube, split["train"])
    test = HyperspectralPatchDataset(scene, split["test"], patch_size=11, band_mean=mean, band_std=std,
                                    split_id=f"final-sf-mask-only-test:{scene_key}:fold-{fold}:init-{seed}")
    backbone = SpectralFormerAdapter(num_bands=int(scene.cube.shape[-1]), patch_size=11, num_classes=int(config["num_classes"]), **spectral_test.ARCHITECTURE)
    b0_payload = torch.load(training.PROJECT_ROOT / source["checkpoint_path"], map_location="cpu")
    if b0_payload.get("step") != 400 or b0_payload.get("split_sha256") != source["split_sha256"]:
        raise ValueError("SpectralFormer B0 metadata mismatch")
    backbone.load_state_dict(b0_payload["model"], strict=True)
    model = ConditionalMissingnessAdapter(backbone, feature_dim=64, bottleneck_dim=16, include_wavelength=False).to(device)
    payload = torch.load(_sf_mask_checkpoint(source), map_location="cpu")
    if payload.get("step") != STEP or payload.get("split_sha256") != source["split_sha256"] or payload.get("include_wavelength") is not False:
        raise ValueError("SpectralFormer Mask-only checkpoint metadata mismatch")
    model.load_state_dict(payload["model"], strict=True)
    if model.trainable_parameter_count() != training.EXPECTED_PARAMS:
        raise ValueError("SpectralFormer Mask-only parameter budget drift")
    all_datasets: dict[str, Any] = {"clean": test}
    specs = {"random_drop_30": ("random_drop", .30), "contiguous_drop_20": ("contiguous_drop", .20),
             "random_drop_10": ("random_drop", .10), "random_drop_50": ("random_drop", .50),
             "contiguous_drop_10": ("contiguous_drop", .10), "contiguous_drop_30": ("contiguous_drop", .30)}
    for name, (kind, severity) in specs.items():
        all_datasets[name] = FixedGridSpectralCorruptionDataset(test, corruption=kind, severity=severity, seed=seed)
    conditions, audit = {}, None
    for name, dataset in all_datasets.items():
        b0, mask, item_audit = _sf_eval_pair(model, dataset, device, int(config["num_classes"]), name == "clean")
        conditions[name] = {"b0": b0, "mask_only": mask}
        audit = item_audit if item_audit is not None else audit
    if audit is None or not audit["exact_equivalence"]:
        raise RuntimeError(f"SpectralFormer Mask-only clean-equivalence failure: {_sf_id(source)}")
    del model
    torch.cuda.empty_cache()
    return {"scene_key": scene_key, "scene": scene.scene_id, "fold": fold, "initialization": seed, "split_sha256": source["split_sha256"],
            "test_samples": len(test), "clean_audit": audit, "conditions": conditions}


def _fold_means(records: list[dict[str, Any]], *, source: str, conditions: dict[str, list[str]]) -> list[dict[str, Any]]:
    rows = []
    for scene in training.SCENES:
        for fold in training.FOLDS:
            units = [r for r in records if (r["key"]["scene"] if source == "center" else r["scene_key"]) == scene and (int(str(r["key"]["fold"]).rsplit("_", 1)[1]) if source == "center" else r["fold"]) == fold]
            if len(units) != 3:
                raise ValueError(f"Incomplete {source} fold: {scene}, {fold}")
            for family, names in conditions.items():
                result = {"backbone": "CenterMamba" if source == "center" else "SpectralFormer", "scene": scene, "fold": fold, "family": family}
                models = ("b0", "mask_only", "ordinary_adapter") if source == "center" else ("b0", "mask_only")
                for model in models:
                    unit_values = []
                    for unit in units:
                        if family == "realistic_overall":
                            by_realistic_family: dict[str, list[float]] = {}
                            for name in names:
                                condition = unit["conditions"][name]
                                by_realistic_family.setdefault(str(condition["family"]), []).append(float(condition[model]["oa"]))
                            if set(by_realistic_family) != {"absorption_related", "spectral_edge", "irregular_sensor_style"}:
                                raise ValueError(f"Unexpected realistic-family set: {sorted(by_realistic_family)}")
                            unit_values.append(statistics.mean(statistics.mean(values) for values in by_realistic_family.values()))
                        else:
                            unit_values.append(statistics.mean(float(unit["conditions"][name][model]["oa"]) for name in names))
                    result[f"{model}_oa"] = float(statistics.mean(unit_values))
                result["mask_minus_b0"] = result["mask_only_oa"] - result["b0_oa"]
                if source == "center": result["ordinary_minus_b0"] = result["ordinary_adapter_oa"] - result["b0_oa"]
                rows.append(result)
    return rows


def _bootstrap(values: list[float], seed: int) -> tuple[float, float, float, int]:
    vector = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(vector), size=(RESAMPLES, len(vector)))
    means = vector[indices].mean(axis=1)
    return float(vector.mean()), float(np.quantile(means, .025)), float(np.quantile(means, .975)), int((vector > 0).sum())


def _summary_rows(fold_rows: list[dict[str, Any]], *, source: str) -> list[dict[str, Any]]:
    rows = []
    for family in sorted({str(x["family"]) for x in fold_rows}):
        units = [x for x in fold_rows if x["family"] == family]
        values = [float(x["mask_minus_b0"]) for x in units]
        mean, low, high, positive = _bootstrap(values, BOOTSTRAP_SEED + len(rows))
        item = {"backbone": "CenterMamba" if source == "center" else "SpectralFormer", "family": family,
                "mask_minus_b0_pp": 100 * mean, "ci95_low_pp": 100 * low, "ci95_high_pp": 100 * high,
                "positive_folds": f"{positive}/9", "mask_oa": statistics.mean(x["mask_only_oa"] for x in units), "b0_oa": statistics.mean(x["b0_oa"] for x in units)}
        if source == "center":
            ordinary = [float(x["ordinary_minus_b0"]) for x in units]
            om, ol, oh, op = _bootstrap(ordinary, BOOTSTRAP_SEED + 100 + len(rows))
            item.update({"ordinary_minus_b0_pp": 100 * om, "ordinary_ci95_low_pp": 100 * ol, "ordinary_ci95_high_pp": 100 * oh,
                         "ordinary_positive_folds": f"{op}/9", "ordinary_oa": statistics.mean(x["ordinary_adapter_oa"] for x in units)})
        rows.append(item)
    return rows


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows: raise ValueError(f"No rows for {path}")
    fields = list(rows[0])
    text = []
    import io
    handle = io.StringIO(); writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    _write_new(path, handle.getvalue())


def _raw_rows(center: list[dict[str, Any]], sf: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    center_rows, sf_rows = [], []
    for item in center:
        key = item["key"]
        for name, value in item["conditions"].items():
            for model in ("b0", "mask_only", "ordinary_adapter"):
                center_rows.append({"scene": key["scene"], "fold": key["fold"], "initialization": key["initialization"],
                                    "domain": value["domain"], "family": value["family"], "condition": name, "model": model,
                                    "oa": value[model]["oa"]})
    for item in sf:
        for name, value in item["conditions"].items():
            family = "clean" if name == "clean" else ("seen" if name in {"random_drop_30", "contiguous_drop_20"} else "unseen_severity")
            for model in ("b0", "mask_only"):
                sf_rows.append({"scene": item["scene_key"], "fold": item["fold"], "initialization": item["initialization"],
                                "family": family, "condition": name, "model": model, "oa": value[model]["oa"]})
    return center_rows, sf_rows


def _clean_rows(center: list[dict[str, Any]], sf: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in center:
        key = item["key"]
        for model, audit in item["clean_audits"].items():
            rows.append({"backbone": "CenterMamba", "scene": key["scene"], "fold": key["fold"], "initialization": key["initialization"], "variant": model, **audit})
    for item in sf:
        rows.append({"backbone": "SpectralFormer", "scene": item["scene_key"], "fold": item["fold"], "initialization": item["initialization"], "variant": "mask_only", **item["clean_audit"]})
    return rows


def _mask_vs_full() -> list[dict[str, Any]]:
    rows = []
    prior = list(csv.DictReader((training.PROJECT_ROOT / "final_wavelength_attribution/wavelength_attribution_fold_summary.csv").open(encoding="utf-8")))
    for row in prior:
        if row["family"] in {"seen", "unseen_severity", "overall_realistic"}:
            rows.append({"backbone": "CenterMamba", "family": row["family"], "scene": row["scene"], "fold": row["fold"],
                         "mask_minus_full_pp": -100 * float(row["delta_lambda"]), "status": "PAIRED_4800_STEP_COMPARISON"})
    rows.append({"backbone": "SpectralFormer", "family": "seen/unseen", "scene": "all", "fold": "all", "mask_minus_full_pp": "NA",
                 "status": "NOT_COMPARABLE: legacy Full CMA used 400 adaptation steps; final Mask-only confirmation uses 4800"})
    return rows


def _decision(center_fold: list[dict[str, Any]], sf_fold: list[dict[str, Any]], clean: list[dict[str, Any]]) -> dict[str, Any]:
    cseen = [x for x in center_fold if x["family"] == "seen"]; creal = [x for x in center_fold if x["family"] == "realistic_overall"]
    sfseen = [x for x in sf_fold if x["family"] == "seen"]
    center_clean = [x for x in clean if x["backbone"] == "CenterMamba" and x["variant"] == "mask_only"]
    sf_clean = [x for x in clean if x["backbone"] == "SpectralFormer"]
    ordinary_clean = [x for x in clean if x["backbone"] == "CenterMamba" and x["variant"] == "ordinary_adapter"]
    c_seen_scenes = sum(statistics.mean(x["mask_minus_b0"] for x in cseen if x["scene"] == scene) > 0 for scene in training.SCENES)
    c_seen_positive = sum(x["mask_minus_b0"] > 0 for x in cseen)
    c_real_mean, _, _, c_real_positive = _bootstrap([x["mask_minus_b0"] for x in creal], BOOTSTRAP_SEED + 501)
    sf_scene_nonnegative = sum(statistics.mean(x["mask_minus_b0"] for x in sfseen if x["scene"] == scene) >= 0 for scene in training.SCENES)
    sf_mean, sf_low, _, sf_positive = _bootstrap([x["mask_minus_b0"] for x in sfseen], BOOTSTRAP_SEED + 502)
    center_exact = sum(bool(x["exact_equivalence"]) for x in center_clean)
    sf_exact = sum(bool(x["exact_equivalence"]) for x in sf_clean)
    mask_final = center_exact == 27 and sf_exact == 27 and c_seen_scenes == 3 and c_seen_positive >= 8 and c_real_mean > 0 and c_real_positive >= 7 and sf_scene_nonnegative == 3 and sf_positive >= 7 and sf_low >= 0
    ordinary_drift = sum((x["prediction_mismatches"] > 0 or x["max_clean_logit_difference"] > 0.0) for x in ordinary_clean)
    mask_seen = [x["mask_minus_b0"] for x in cseen]; ordinary_seen = [x["ordinary_minus_b0"] for x in cseen]
    mask_real = [x["mask_minus_b0"] for x in creal]; ordinary_real = [x["ordinary_minus_b0"] for x in creal]
    close = statistics.mean(np.subtract(mask_seen, ordinary_seen)) >= -0.01 and statistics.mean(np.subtract(mask_real, ordinary_real)) >= -0.01
    if center_exact == 27 and ordinary_drift > 0 and close: hard = "STRONG SUPPORT"
    elif center_exact == 27 and ordinary_drift > 0 and statistics.mean(mask_seen) > 0: hard = "SUPPORT"
    else: hard = "WEAK"
    return {"final_model": "FINAL MODEL = MASK-ONLY CMA" if mask_final else "FINAL MODEL = FULL CMA-v1",
            "wavelength_decision": "REMOVE FROM FINAL METHOD", "hard_gate_decision": hard,
            "center_mask_clean": f"{center_exact}/27", "spectralformer_mask_clean": f"{sf_exact}/27", "ordinary_clean_drift_units": f"{ordinary_drift}/27",
            "center_seen_positive_folds": f"{c_seen_positive}/9", "center_realistic_positive_folds": f"{c_real_positive}/9",
            "spectralformer_seen_positive_folds": f"{sf_positive}/9", "spectralformer_seen_ci_low_pp": 100 * sf_low}


def _report(decision: dict[str, Any], center_summary: list[dict[str, Any]], sf_summary: list[dict[str, Any]]) -> str:
    lines = ["# CMA Final Model Confirmation and Hard-Gate Ablation", "", f"## {decision['final_model']}", "",
             f"- Wavelength decision: **{decision['wavelength_decision']}**.", f"- Hard-gate decision: **{decision['hard_gate_decision']}**.",
             f"- Clean exact-equivalence: CenterMamba Mask-only {decision['center_mask_clean']}; SpectralFormer Mask-only {decision['spectralformer_mask_clean']}.",
             f"- Ordinary adapter clean-drift units: {decision['ordinary_clean_drift_units']}.", "", "## Fold-level inference", "",
             "Each reported paired inference uses nine spatial folds after averaging three initializations per fold.", "",
             "| Backbone | Family | Mask-only Δ vs B0 (pp) | 95% CI (pp) | Positive folds |",
             "|---|---|---:|---:|---:|"]
    for row in center_summary + sf_summary:
        lines.append(f"| {row['backbone']} | {row['family']} | {row['mask_minus_b0_pp']:+.2f} | [{row['ci95_low_pp']:+.2f}, {row['ci95_high_pp']:+.2f}] | {row['positive_folds']} |")
    lines.extend(["", "## Claim audit", "",
                  "Allowed claims are limited to exact clean-function preservation, clean-safe conditional adaptation, realistic held-out degradation-family robustness, parameter efficiency, and validation on one SSM/Mamba plus one Transformer HSI backbone.",
                  "Forbidden claims: wavelength-aware superiority, architecture independence, universal applicability, universal superiority, highest OA, negligible inference overhead, and strong unseen-generalization claims beyond the measured protocol.", ""])
    return "\n".join(lines)


def preflight() -> None:
    manifest, center, sf = _validate_complete_training()
    path = resolve_asset_path(ROOT / "sealed_evaluation_manifest.json")
    if path.exists():
        document = _validate_evaluation_manifest(path)
        print(json.dumps({"status": "PREFLIGHT_PASS_EXISTING_SEAL", "evaluation_manifest_sha256": _sha256(path), "test_metrics_opened": document["test_metrics_opened"]}, indent=2))
        return
    print(json.dumps({"status": "PREFLIGHT_PASS_NO_TEST_ACCESS", "training_manifest_sha256": manifest["manifest_sha256"], "center_units": len(center), "spectralformer_units": len(sf), "test_metrics_opened": False}, indent=2))


def evaluate(resume: bool) -> None:
    manifest, center_sources, sf_sources = _validate_complete_training()
    seal_path = resolve_asset_path(ROOT / "sealed_evaluation_manifest.json")
    if seal_path.exists():
        sealed = _validate_evaluation_manifest(seal_path)
        if not resume: raise FileExistsError("Evaluation seal exists; use --resume only")
    else:
        sealed = _evaluation_manifest(manifest, center_sources, sf_sources)
        _write_new_json(seal_path, sealed)
    seal_hash = _sha256(seal_path)
    state_path = resolve_asset_path(ROOT / "evaluation_state.json")
    if state_path.exists(): state = _read(state_path)
    else:
        state = {"evaluation_manifest_sha256": seal_hash, "test_metrics_opened": True, "center_records": {}, "spectralformer_records": {}, "status": "EVALUATION_IN_PROGRESS"}
        _write_new_json(state_path, state)
    if state.get("evaluation_manifest_sha256") != seal_hash: raise ValueError("Evaluation state / seal mismatch")
    protocol, masks = realistic.validate_protocol(training.PROJECT_ROOT / sealed["realistic_protocol"]["path"])
    if protocol.get("manifest_sha256") != sealed["realistic_protocol"]["required_manifest_sha256"]: raise ValueError("Realistic protocol mismatch")
    device = torch.device("cuda")
    for index, source in enumerate(center_sources, 1):
        identifier = _center_id(source)
        if identifier not in state["center_records"]:
            print(json.dumps({"event": "center_start", "index": index, "total": 27, **source["key"]}), flush=True)
            state["center_records"][identifier] = _center_record(source, masks, device)
            _write_state(state_path, state)
    for index, source in enumerate(sf_sources, 1):
        identifier = _sf_id(source)
        if identifier not in state["spectralformer_records"]:
            print(json.dumps({"event": "spectralformer_start", "index": index, "total": 27, "scene": source["scene_key"], "fold": source["fold"], "initialization": source["initialization_seed"]}), flush=True)
            state["spectralformer_records"][identifier] = _sf_record(source, device)
            _write_state(state_path, state)
    if len(state["center_records"]) != 27 or len(state["spectralformer_records"]) != 27: raise RuntimeError("Evaluation matrix incomplete")
    center, sf = list(state["center_records"].values()), list(state["spectralformer_records"].values())
    center_raw, sf_raw = _raw_rows(center, sf); clean = _clean_rows(center, sf)
    center_folds = _fold_means(center, source="center", conditions={"seen": ["random_drop_30", "contiguous_drop_20"], "unseen_severity": ["random_drop_10", "random_drop_50", "contiguous_drop_10", "contiguous_drop_30"], "realistic_overall": [name for name in next(iter(center))["conditions"] if next(iter(center))["conditions"][name]["domain"] == "realistic"]})
    sf_folds = _fold_means(sf, source="spectralformer", conditions={"seen": ["random_drop_30", "contiguous_drop_20"], "unseen_severity": ["random_drop_10", "random_drop_50", "contiguous_drop_10", "contiguous_drop_30"]})
    center_summary, sf_summary = _summary_rows(center_folds, source="center"), _summary_rows(sf_folds, source="spectralformer")
    decision = _decision(center_folds, sf_folds, clean)
    _csv(resolve_asset_path(ROOT / "mask_only/centermamba_raw.csv"), [x for x in center_raw if x["model"] in {"b0", "mask_only"}])
    _csv(resolve_asset_path(ROOT / "mask_only/centermamba_fold_summary.csv"), [{k: v for k, v in x.items() if k != "ordinary_adapter_oa" and k != "ordinary_minus_b0"} for x in center_folds])
    _csv(resolve_asset_path(ROOT / "mask_only/spectralformer_raw.csv"), sf_raw); _csv(resolve_asset_path(ROOT / "mask_only/spectralformer_fold_summary.csv"), sf_folds); _csv(resolve_asset_path(ROOT / "mask_only/mask_only_vs_full.csv"), _mask_vs_full())
    _csv(resolve_asset_path(ROOT / "hard_gate_ablation/final_cma_raw.csv"), [x for x in center_raw if x["model"] == "mask_only"])
    _csv(resolve_asset_path(ROOT / "hard_gate_ablation/ordinary_adapter_raw.csv"), [x for x in center_raw if x["model"] == "ordinary_adapter"])
    _csv(resolve_asset_path(ROOT / "hard_gate_ablation/hard_gate_fold_summary.csv"), center_folds); _csv(resolve_asset_path(ROOT / "hard_gate_ablation/clean_drift_audit.csv"), clean)
    _write_new(resolve_asset_path(ROOT / "mask_only/mask_only_final_report.md"), _report(decision, center_summary, sf_summary))
    _write_new(resolve_asset_path(ROOT / "hard_gate_ablation/hard_gate_ablation_report.md"), _report(decision, center_summary, []))
    _write_new(resolve_asset_path(ROOT / "final_freeze_report.md"), _report(decision, center_summary, sf_summary))
    _write_new_json(resolve_asset_path(ROOT / "evaluation_complete.json"), {"status": "COMPLETE_FINAL_MODEL_CONFIRMATION", "decision": decision, "evaluation_manifest_sha256": seal_hash, "test_metrics_opened": True})
    state["status"] = "COMPLETE_FINAL_MODEL_CONFIRMATION"; _write_state(state_path, state)
    print(json.dumps({"status": state["status"], **decision}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true"); parser.add_argument("--evaluate", action="store_true"); parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.preflight_only == args.evaluate: parser.error("Choose exactly one of --preflight-only or --evaluate")
    if args.preflight_only: preflight()
    else: evaluate(args.resume)


if __name__ == "__main__": main()
