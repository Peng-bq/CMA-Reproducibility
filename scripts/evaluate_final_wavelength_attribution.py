"""Evaluate the sealed Mask-only CMA arm against frozen Full CMA-v1 evidence.

This evaluator is intentionally unusable until all 27 no-test Mask-only
training units are complete.  It seals every D0 checkpoint, the frozen Full
sources, and the two pre-existing Full result artifacts before constructing
any test patch.  Inference is D0 only: Full values are read from the already
sealed one-time evaluations, never re-trained or re-selected.
"""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
import csv
import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

import evaluate_cma_v1_spatial_replication as primary
import evaluate_realistic_degradation_protocol as realistic
import run_final_wavelength_attribution_training as training
from lambda_mamba.models.conditional_missingness_adapter import ConditionalMissingnessAdapter
from run_conditional_missingness_adapter import evaluate_adapter, load_legacy_checkpoint
from run_phase10_sensor_response import make_loader, move_view, seed_everything


ROOT = training.ROOT
PROTOCOL_VERSION = training.PROTOCOL_VERSION
STEP = training.STEP
EXPECTED_PARAMS = training.EXPECTED_PARAMS
BOOTSTRAP_SEED = 20260915
BOOTSTRAP_RESAMPLES = 10_000


def sha256_file(path: Path) -> str:
    return training.sha256_file(path)


def read_json(path: Path) -> dict[str, Any]:
    return training.read_json(path)


def write_new_text(path: Path, text: str) -> None:
    training.write_new_text(path, text)


def write_new_json(path: Path, payload: dict[str, Any]) -> None:
    training.write_new_json(path, payload)


def write_state(path: Path, payload: dict[str, Any]) -> None:
    training.write_state(path, payload)


def csv_text(rows: list[dict[str, Any]], columns: list[str]) -> str:
    from io import StringIO
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def source_key(source: dict[str, Any]) -> tuple[str, str, int]:
    return training.source_key(source)


def source_id(source: dict[str, Any]) -> str:
    return training.source_id(source)


def d0_paths(source: dict[str, Any]) -> tuple[Path, Path, Path]:
    root = training.unit_dir(source)
    return root / "training_manifest.json", root / f"conditional_adapter_mask_only_{STEP}.pt", root / "training_complete.json"


def validate_training() -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    protocol, sources = training.validate_manifest()
    state_path = resolve_asset_path(ROOT / "training_state.json")
    state = read_json(state_path)
    if state.get("protocol_manifest_sha256") != protocol["manifest_sha256"]:
        raise ValueError("Training-state protocol SHA mismatch")
    if state.get("status") != "MASK_ONLY_TRAINING_COMPLETE_TEST_NOT_OPENED" or state.get("test_metrics_used") is not False:
        raise ValueError("Mask-only training is not complete in its no-test state")
    if len(state.get("completed_units", [])) != 27:
        raise ValueError("Expected 27 completed Mask-only units")
    recorded = {(str(item["scene"]), str(item["fold"]), int(item["initialization"])): item for item in state["completed_units"]}
    if set(recorded) != {source_key(source) for source in sources}:
        raise ValueError("Mask-only completed-unit matrix differs from frozen Full matrix")
    for source in sources:
        unit_manifest, checkpoint, complete_path = d0_paths(source)
        if not all(path.is_file() for path in (unit_manifest, checkpoint, complete_path)):
            raise FileNotFoundError(f"Missing Mask-only unit artifact: {source_id(source)}")
        unit = read_json(unit_manifest)
        complete = read_json(complete_path)
        if unit.get("protocol_manifest_sha256") != protocol["manifest_sha256"] or complete.get("protocol_manifest_sha256") != protocol["manifest_sha256"]:
            raise ValueError(f"Mask-only protocol mismatch: {source_id(source)}")
        if unit.get("source") != source["key"] or complete.get("source") != source["key"]:
            raise ValueError(f"Mask-only source mismatch: {source_id(source)}")
        if unit.get("variant") != "mask_only_descriptor" or unit.get("include_wavelength") is not False:
            raise ValueError(f"Unexpected Mask-only definition: {source_id(source)}")
        if int(unit.get("descriptor_width", -1)) != 8 or int(unit.get("trainable_parameters", -1)) != EXPECTED_PARAMS:
            raise ValueError(f"Mask-only parameter protocol mismatch: {source_id(source)}")
        audit = unit.get("clean_equivalence", {})
        if audit.get("status") != "PASS" or any(float(audit.get(name, float("inf"))) != 0.0 for name in (
            "clean_prediction_mismatch", "max_clean_logit_difference", "clean_gate_max", "gated_adapter_output_norm_max",
        )):
            raise ValueError(f"Mask-only training clean audit failed: {source_id(source)}")
        if complete.get("checkpoint_sha256") != sha256_file(checkpoint):
            raise ValueError(f"Mask-only checkpoint hash mismatch: {source_id(source)}")
    return protocol, sources, state


def full_artifacts() -> dict[str, Path]:
    paths = {
        "realistic_protocol": realistic.PROJECT_ROOT / "final_evidence/realistic_degradation/realistic_degradation_protocol_manifest.json",
        "full_realistic_results": realistic.PROJECT_ROOT / "final_evidence/realistic_degradation/realistic_degradation_results.csv",
        "full_controlled_results": realistic.PROJECT_ROOT / "reports/spatial_replication/cma_v1_spatial_replication_results.json",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths


def parse_full_results(paths: dict[str, Path], sources: list[dict[str, Any]]) -> tuple[dict[tuple[str, str, int, str], float], dict[tuple[str, str, int], dict[str, float]], int]:
    full_realistic: dict[tuple[str, str, int, str], float] = {}
    full_clean_audits: set[tuple[str, str, int]] = set()
    with paths["full_realistic_results"].open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (str(row["scene"]), str(row["fold"]), int(row["initialization"]), str(row["degradation_condition"]))
            if key in full_realistic:
                raise ValueError(f"Duplicate frozen Full realistic result: {key}")
            if row["clean_exact_pass"] != "PASS" or any(float(row[name]) != 0.0 for name in (
                "clean_prediction_mismatch", "max_clean_logit_difference", "clean_gate_max", "gated_adapter_output_norm_max",
            )):
                raise ValueError(f"Frozen Full clean audit failed: {key[:3]}")
            full_clean_audits.add(key[:3])
            full_realistic[key] = float(row["cma_oa"])
    if len(full_realistic) != 135 or full_clean_audits != {source_key(source) for source in sources}:
        raise ValueError("Frozen Full realistic matrix is incomplete")
    report = read_json(paths["full_controlled_results"])
    controlled: dict[tuple[str, str, int], dict[str, float]] = {}
    for record in report.get("records_detail", []):
        key = (str(record["scene"]), str(record["fold"]), int(record["initialization"]))
        summary = record.get("summary", {}).get("B2_CMA_v1", {})
        if key in controlled:
            raise ValueError(f"Duplicate frozen Full controlled result: {key}")
        controlled[key] = {
            "seen": float(summary["seen_mean_oa"]),
            "unseen_severity": float(summary["unseen_mean_oa"]),
        }
    if set(controlled) != {source_key(source) for source in sources}:
        raise ValueError("Frozen Full controlled matrix is incomplete")
    return full_realistic, controlled, len(full_clean_audits)


def evaluation_input_manifest(protocol: dict[str, Any], sources: list[dict[str, Any]], training_state: dict[str, Any]) -> dict[str, Any]:
    artifacts = full_artifacts()
    _, _, full_clean_passes = parse_full_results(artifacts, sources)
    d0 = []
    for source in sources:
        unit_manifest, checkpoint, complete = d0_paths(source)
        d0.append({
            **source["key"],
            "training_manifest": {"path": str(unit_manifest), "sha256": sha256_file(unit_manifest)},
            "checkpoint": {"path": str(checkpoint), "sha256": sha256_file(checkpoint)},
            "training_complete": {"path": str(complete), "sha256": sha256_file(complete)},
        })
    return {
        "status": "SEALED_BEFORE_MASK_ONLY_TEST",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_version": PROTOCOL_VERSION,
        "training_protocol_sha256": protocol["manifest_sha256"],
        "training_state": {"path": str(resolve_asset_path(ROOT / "training_state.json")), "sha256": sha256_file(resolve_asset_path(ROOT / "training_state.json"))},
        "evaluator": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__).resolve())},
        "full_artifacts": {name: {"path": str(path), "sha256": sha256_file(path)} for name, path in artifacts.items()},
        "full_clean_equivalence_passes": f"{full_clean_passes}/27",
        "mask_only_units": d0,
        "test_metrics_opened": False,
        "inference_unit": "spatial fold after averaging three initialization seeds",
        "primary_aggregation": "mean within family conditions, then equal weighting across absorption-related, spectral-edge, and irregular sensor-style families",
        "secondary_metrics": ["seen", "unseen_severity"],
    }


@torch.no_grad()
def test_clean_audit(model: ConditionalMissingnessAdapter, clean, config: dict[str, Any], device: torch.device, seed: int) -> dict[str, Any]:
    model.eval()
    count = mismatch = 0
    maximum = gate_max = output_max = 0.0
    for batch in make_loader(clean, config, shuffle=False, seed=seed):
        x, wavelength, mask, _ = move_view(batch, device)
        base = model.backbone(x)
        adapted, diagnostics = model(x, mask, wavelength, return_diagnostics=True)
        mismatch += int((base.argmax(dim=-1) != adapted.argmax(dim=-1)).sum().item())
        maximum = max(maximum, float((base - adapted).abs().max().item()))
        gate_max = max(gate_max, float(diagnostics.gate.abs().max().item()))
        output_max = max(output_max, float(diagnostics.adapter_output_norm.abs().max().item()))
        count += len(x)
    result = {
        "samples": count, "clean_prediction_mismatch": mismatch, "max_clean_logit_difference": maximum,
        "clean_gate_max": gate_max, "gated_adapter_output_norm_max": output_max,
    }
    result["status"] = "PASS" if mismatch == 0 and maximum == 0.0 and gate_max == 0.0 and output_max == 0.0 else "FAIL"
    return result


def load_mask_only(source: dict[str, Any], clean, device: torch.device) -> ConditionalMissingnessAdapter:
    classes = int(source["data"]["num_classes"])
    backbone, _ = load_legacy_checkpoint(
        source["clean_checkpoint"], in_features=int(clean[0]["x"].shape[0]), hidden_dim=64,
        num_classes=classes, expected_split_sha256=source["split_sha256"], device=device,
    )
    model = ConditionalMissingnessAdapter(backbone, feature_dim=64, bottleneck_dim=16, include_wavelength=False).to(device)
    _, checkpoint, _ = d0_paths(source)
    payload = torch.load(checkpoint, map_location="cpu")
    if payload.get("split_sha256") != source["split_sha256"] or int(payload.get("step", -1)) != STEP:
        raise ValueError(f"Mask-only checkpoint source/step mismatch: {checkpoint}")
    if payload.get("descriptor_mode") != "mask_only" or payload.get("include_wavelength") is not False:
        raise ValueError(f"Mask-only descriptor mismatch: {checkpoint}")
    model.load_state_dict(payload["model"], strict=True)
    if model.trainable_parameter_count() != EXPECTED_PARAMS:
        raise ValueError("Mask-only parameter count differs from sealed plan")
    return model


def evaluate_mask_only_source(source: dict[str, Any], masks: dict[tuple[str, str], dict[str, Any]], state: dict[str, Any], device: torch.device, persist) -> dict[str, Any]:
    zero_fill, _, _ = primary.make_test_datasets(source)
    clean = zero_fill["clean"]
    config = primary.load_yaml(source["config_path"])
    classes = int(source["data"]["num_classes"])
    initialization = int(source["key"]["initialization"])
    seed_everything(initialization)
    model = load_mask_only(source, clean, device)
    identifier = source_id(source)
    partial = state["partial"].setdefault(identifier, {"realistic": {}, "controlled": {}})
    if "clean_audit" not in partial:
        print(json.dumps({"event": "clean_audit_start", **source["key"]}), flush=True)
        partial["clean_audit"] = test_clean_audit(model, clean, config, device, initialization)
        persist()
        print(json.dumps({"event": "clean_audit_complete", **partial["clean_audit"], **source["key"]}), flush=True)
    if partial["clean_audit"]["status"] != "PASS":
        raise RuntimeError(f"Mask-only test clean-equivalence failure: {identifier}")
    for condition in realistic.condition_records_for_source(source, masks):
        name = str(condition["degradation_condition"])
        if name in partial["realistic"]:
            continue
        dataset = realistic.FixedWavelengthMaskDataset(clean, condition["masked_band_indices_0_based"], name)
        print(json.dumps({"event": "realistic_start", "condition": name, **source["key"]}), flush=True)
        result = evaluate_adapter(model, dataset, config, device, classes, initialization)
        partial["realistic"][name] = {"protocol_condition": condition, "mask_only": result}
        persist()
        print(json.dumps({"event": "realistic_complete", "condition": name, "mask_only_oa": result["oa"], **source["key"]}), flush=True)
    for name in ("seen", "unseen_severity"):
        if name in partial["controlled"]:
            continue
        if name == "seen":
            datasets = (zero_fill["random_drop_30"], zero_fill["contiguous_drop_20"])
        else:
            datasets = (zero_fill["random_drop_10"], zero_fill["random_drop_50"], zero_fill["contiguous_drop_10"], zero_fill["contiguous_drop_30"])
        values = [evaluate_adapter(model, dataset, config, device, classes, initialization)["oa"] for dataset in datasets]
        partial["controlled"][name] = {"mask_only_oa": float(statistics.mean(values)), "components": len(values)}
        persist()
        print(json.dumps({"event": "controlled_complete", "condition": name, "mask_only_oa": partial["controlled"][name]["mask_only_oa"], **source["key"]}), flush=True)
    if len(partial["realistic"]) != 5 or set(partial["controlled"]) != {"seen", "unseen_severity"}:
        raise RuntimeError(f"Incomplete D0 test unit: {identifier}")
    del model
    torch.cuda.empty_cache()
    return {**source["key"], "clean_audit": partial["clean_audit"], "realistic": partial["realistic"], "controlled": partial["controlled"]}


def bootstrap_equal_scene(fold_values: dict[tuple[str, str], float]) -> tuple[float, float, float, int]:
    scenes = tuple(primary.SCENES)
    expected = {(scene, fold) for scene in scenes for fold in primary.FOLDS}
    if set(fold_values) != expected:
        raise ValueError("Incomplete fold matrix for paired bootstrap")
    point = float(statistics.mean(statistics.mean(fold_values[(scene, fold)] for fold in primary.FOLDS) for scene in scenes))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
    for draw in range(BOOTSTRAP_RESAMPLES):
        scene_means = []
        for scene in scenes:
            selected = rng.integers(0, len(primary.FOLDS), size=len(primary.FOLDS))
            scene_means.append(statistics.mean(fold_values[(scene, primary.FOLDS[index])] for index in selected))
        draws[draw] = statistics.mean(scene_means)
    return point, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975)), sum(value > 0 for value in fold_values.values())


def family_for(condition: dict[str, Any]) -> str:
    if condition["degradation_family"] in {"atmospheric_absorption_style", "absorption_adjacent"}:
        return "absorption_related"
    return str(condition["degradation_family"])


def build_raw_rows(records: list[dict[str, Any]], full_realistic: dict[tuple[str, str, int, str], float], full_controlled: dict[tuple[str, str, int], dict[str, float]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        key = (str(record["scene"]), str(record["fold"]), int(record["initialization"]))
        for name, result in record["realistic"].items():
            condition = result["protocol_condition"]
            full = full_realistic[(key[0], key[1], key[2], name)]
            mask = float(result["mask_only"]["oa"])
            rows.append({
                "scene": key[0], "fold": key[1], "initialization": key[2], "domain": "realistic",
                "analysis_family": family_for(condition), "condition": name,
                "actual_missing_ratio": condition["actual_missing_ratio"], "full_oa": full, "mask_only_oa": mask, "delta_lambda": full - mask,
            })
        for name, result in record["controlled"].items():
            full = full_controlled[key][name]
            mask = float(result["mask_only_oa"])
            rows.append({
                "scene": key[0], "fold": key[1], "initialization": key[2], "domain": "controlled",
                "analysis_family": name, "condition": name, "actual_missing_ratio": "",
                "full_oa": full, "mask_only_oa": mask, "delta_lambda": full - mask,
            })
    return rows


def aggregate(rows: list[dict[str, Any]], records: list[dict[str, Any]], protocol: dict[str, Any]) -> dict[str, Any]:
    if len(records) != 27 or not all(record["clean_audit"]["status"] == "PASS" for record in records):
        raise ValueError("Incomplete or clean-unsafe Mask-only result matrix")
    families = ("absorption_related", "spectral_edge", "irregular_sensor_style", "seen", "unseen_severity")
    summary: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    family_fold_values: dict[str, dict[tuple[str, str], dict[str, float]]] = {}
    for family in families:
        family_rows = [row for row in rows if row["analysis_family"] == family]
        expected_per_source = 3 if family == "spectral_edge" else 1
        fold_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in family_rows:
            fold_map.setdefault((row["scene"], row["fold"]), []).append(row)
        values: dict[tuple[str, str], dict[str, float]] = {}
        for scene in primary.SCENES:
            for fold in primary.FOLDS:
                subset = fold_map.get((scene, fold), [])
                if len(subset) != 3 * expected_per_source:
                    raise ValueError(f"Expected paired source rows for {family}/{scene}/{fold}")
                by_init: dict[int, list[dict[str, Any]]] = {}
                for row in subset:
                    by_init.setdefault(int(row["initialization"]), []).append(row)
                if set(by_init) != set(primary.INITIALIZATIONS) or any(len(value) != expected_per_source for value in by_init.values()):
                    raise ValueError(f"Incomplete initializations for {family}/{scene}/{fold}")
                init_means = [
                    {metric: statistics.mean(float(row[metric]) for row in init_rows) for metric in ("full_oa", "mask_only_oa", "delta_lambda")}
                    for init_rows in by_init.values()
                ]
                values[(scene, fold)] = {metric: statistics.mean(item[metric] for item in init_means) for metric in ("full_oa", "mask_only_oa", "delta_lambda")}
                fold_rows.append({"family": family, "scene": scene, "fold": fold, **values[(scene, fold)]})
        family_fold_values[family] = values
        for scene in primary.SCENES:
            scene_values = [values[(scene, fold)] for fold in primary.FOLDS]
            summary.append({
                "family": family, "scene": scene,
                **{f"{metric}_mean": statistics.mean(item[metric] for item in scene_values) for metric in ("full_oa", "mask_only_oa", "delta_lambda")},
                **{f"{metric}_sample_std": statistics.stdev(item[metric] for item in scene_values) for metric in ("full_oa", "mask_only_oa", "delta_lambda")},
            })
        point, low, high, positive = bootstrap_equal_scene({key: value["delta_lambda"] for key, value in values.items()})
        bootstrap_rows.append({"family": family, "equal_scene_delta_lambda": point, "ci95_low": low, "ci95_high": high, "full_better_folds": positive})

    overall_values: dict[tuple[str, str], dict[str, float]] = {}
    for scene in primary.SCENES:
        for fold in primary.FOLDS:
            components = [family_fold_values[name][(scene, fold)] for name in ("absorption_related", "spectral_edge", "irregular_sensor_style")]
            overall_values[(scene, fold)] = {metric: statistics.mean(item[metric] for item in components) for metric in ("full_oa", "mask_only_oa", "delta_lambda")}
            fold_rows.append({"family": "overall_realistic", "scene": scene, "fold": fold, **overall_values[(scene, fold)]})
    for scene in primary.SCENES:
        scene_values = [overall_values[(scene, fold)] for fold in primary.FOLDS]
        summary.append({
            "family": "overall_realistic", "scene": scene,
            **{f"{metric}_mean": statistics.mean(item[metric] for item in scene_values) for metric in ("full_oa", "mask_only_oa", "delta_lambda")},
            **{f"{metric}_sample_std": statistics.stdev(item[metric] for item in scene_values) for metric in ("full_oa", "mask_only_oa", "delta_lambda")},
        })
    point, low, high, positive = bootstrap_equal_scene({key: value["delta_lambda"] for key, value in overall_values.items()})
    bootstrap_rows.append({"family": "overall_realistic", "equal_scene_delta_lambda": point, "ci95_low": low, "ci95_high": high, "full_better_folds": positive})
    by_family = {row["family"]: row for row in bootstrap_rows}
    overall = by_family["overall_realistic"]
    positive_realistic = sum(by_family[name]["equal_scene_delta_lambda"] > 0 for name in ("absorption_related", "spectral_edge", "irregular_sensor_style"))
    scene_nonnegative = sum(row["delta_lambda_mean"] >= 0 for row in summary if row["family"] == "overall_realistic")
    supported = bool(overall["equal_scene_delta_lambda"] > 0 and overall["ci95_low"] > 0 and overall["full_better_folds"] >= 7 and positive_realistic >= 2 and scene_nonnegative >= 2)
    negative = bool(overall["ci95_high"] < 0 or overall["full_better_folds"] <= 3)
    decision = "WAVELENGTH-SUPPORTED" if supported else "NEGATIVE" if negative else "NEUTRAL"
    return {
        "status": "COMPLETE_WAVELENGTH_ATTRIBUTION", "protocol_version": protocol["protocol_version"],
        "training_protocol_sha256": protocol["manifest_sha256"], "clean_equivalence": {"full": "27/27 PASS", "mask_only": "27/27 PASS"},
        "decision": decision, "scene_summary": summary, "fold_summary": fold_rows, "bootstrap": bootstrap_rows,
        "criteria": {"positive_realistic_families": positive_realistic, "nonnegative_realistic_scenes": scene_nonnegative, "overall": overall},
    }


def report_markdown(report: dict[str, Any], full_params: int, mask_params: int) -> str:
    boot = {item["family"]: item for item in report["bootstrap"]}
    scene = report["scene_summary"]
    lines = [
        "# CMA-v1 Wavelength Attribution and Final Experimental Freeze", "",
        f"**Decision: {report['decision']}**", "",
        f"Training protocol: `{report['protocol_version']}`; SHA-256: `{report['training_protocol_sha256']}`.", "",
        "## Clean Safety", "",
        "| Variant | Exact clean equivalence |", "|---|---:|", f"| Full descriptor | {report['clean_equivalence']['full']} |", f"| Mask-only descriptor | {report['clean_equivalence']['mask_only']} |", "",
        "Both variants require zero prediction mismatch, zero maximum clean-logit difference, zero clean gate, and zero gated adapter output.", "",
        "## Realistic-Family Attribution", "",
        "| Family | Full OA | Mask-only OA | Delta lambda (pp) | 95% CI (pp) | Full-better folds |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for family, label in (("absorption_related", "Absorption-related"), ("spectral_edge", "Spectral-edge"), ("irregular_sensor_style", "Irregular sensor-style"), ("overall_realistic", "Overall realistic")):
        entries = [item for item in scene if item["family"] == family]
        full = statistics.mean(item["full_oa_mean"] for item in entries)
        mask = statistics.mean(item["mask_only_oa_mean"] for item in entries)
        item = boot[family]
        lines.append(f"| {label} | {100*full:.2f} | {100*mask:.2f} | {100*item['equal_scene_delta_lambda']:+.2f} | [{100*item['ci95_low']:+.2f}, {100*item['ci95_high']:+.2f}] | {item['full_better_folds']}/9 |")
    lines.extend(["", "## Controlled Corruptions (Secondary)", "", "| Family | Delta lambda (pp) | 95% CI (pp) | Full-better folds |", "|---|---:|---:|---:|"])
    for family, label in (("seen", "Seen"), ("unseen_severity", "Unseen severity")):
        item = boot[family]
        lines.append(f"| {label} | {100*item['equal_scene_delta_lambda']:+.2f} | [{100*item['ci95_low']:+.2f}, {100*item['ci95_high']:+.2f}] | {item['full_better_folds']}/9 |")
    lines.extend(["", "## Parameter Audit", "", "| Variant | Trainable parameters |", "|---|---:|", f"| Full descriptor | {full_params} |", f"| Mask-only descriptor | {mask_params} |", f"| Difference | {full_params - mask_params} |", ""])
    if report["decision"] == "WAVELENGTH-SUPPORTED":
        claim = "Allowed: wavelength geometry provides an additional robustness benefit under physically structured spectral degradation. Forbidden: wavelength information is essential."
    elif report["decision"] == "NEUTRAL":
        claim = "Allowed: wavelength metadata is an auxiliary descriptor component. Forbidden: wavelength geometry is independently established as a source of improvement."
    else:
        claim = "Allowed: the clean-safe CMA result. Forbidden: wavelength-aware robustness or wavelength-geometry contribution claims."
    lines.extend(["## Final Claim Recommendation", "", claim, "", "## Freeze", "", "This closes the predeclared attribution experiment. No new backbone, corruption family, PEFT baseline, gate, adapter, loss, descriptor, or training strategy is authorized absent a reviewer request.", ""])
    return "\n".join(lines)


def preflight() -> None:
    protocol, sources, state = validate_training()
    artifacts = full_artifacts()
    parse_full_results(artifacts, sources)
    print(json.dumps({
        "status": "PASS", "sources": len(sources), "training_protocol_sha256": protocol["manifest_sha256"],
        "mask_only_test_metrics_opened": state["test_metrics_used"], "full_artifacts": sorted(artifacts),
    }, indent=2))


def evaluate(*, resume: bool) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Wavelength-attribution evaluation requires CUDA")
    protocol, sources, training_state = validate_training()
    protocol_path = resolve_asset_path(ROOT / "wavelength_attribution_training_manifest.json")
    realistic_protocol, masks = realistic.validate_protocol(realistic.PROJECT_ROOT / "final_evidence/realistic_degradation/realistic_degradation_protocol_manifest.json")
    if realistic_protocol["manifest_sha256"] != "05e01ba29525f5f0d690a42123bfe4ca9ffa82604b988f92816ec028a3d364bc":
        raise ValueError("Realistic protocol hash differs from the approved seal")
    input_path = resolve_asset_path(ROOT / "sealed_evaluation_input_manifest.json")
    state_path = resolve_asset_path(ROOT / "evaluation_state.json")
    outputs = (
        resolve_asset_path(ROOT / "wavelength_attribution_raw.csv"), resolve_asset_path(ROOT / "wavelength_attribution_fold_summary.csv"),
        resolve_asset_path(ROOT / "wavelength_attribution_scene_summary.csv"), resolve_asset_path(ROOT / "wavelength_attribution_bootstrap.csv"),
        resolve_asset_path(ROOT / "wavelength_attribution_param_audit.csv"), resolve_asset_path(ROOT / "wavelength_attribution_report.md"), resolve_asset_path(ROOT / "evaluation_complete.json"),
    )
    if any(path.exists() for path in outputs):
        raise FileExistsError("Final attribution output already exists; overwriting is forbidden")
    expected_input = evaluation_input_manifest(protocol, sources, training_state)
    if resume:
        if not input_path.is_file() or not state_path.is_file():
            raise FileNotFoundError("Resume requires the original sealed evaluation input and state")
        input_manifest = read_json(input_path)
        comparable = lambda payload: {key: value for key, value in payload.items() if key != "created_utc"}
        if comparable(input_manifest) != comparable(expected_input):
            raise ValueError("Cannot resume: evaluator, sources, checkpoints, or frozen artifacts changed")
        state = read_json(state_path)
        if state.get("input_manifest_sha256") != sha256_file(input_path) or state.get("test_metrics_opened") is not True:
            raise ValueError("Resume state does not match its sealed test input")
    else:
        if input_path.exists() or state_path.exists():
            raise FileExistsError("Evaluation already started; use --resume only with unchanged sealed inputs")
        input_manifest = expected_input
        write_new_json(input_path, input_manifest)
        state = {"input_manifest_sha256": sha256_file(input_path), "test_metrics_opened": True, "partial": {}, "completed_records": []}
        write_new_json(state_path, state)
    device = torch.device("cuda")
    completed = {source_id({"key": record}) for record in state["completed_records"]}
    for index, source in enumerate(sources, start=1):
        if source_id(source) in completed:
            continue
        print(json.dumps({"event": "source_start", "index": index, "total": len(sources), **source["key"]}), flush=True)
        record = evaluate_mask_only_source(source, masks, state, device, lambda: write_state(state_path, state))
        state["completed_records"].append(record)
        state["partial"].pop(source_id(source), None)
        write_state(state_path, state)
    if len(state["completed_records"]) != 27:
        raise RuntimeError("Final attribution test matrix is incomplete")
    artifacts = full_artifacts()
    full_realistic, full_controlled, _ = parse_full_results(artifacts, sources)
    raw_rows = build_raw_rows(state["completed_records"], full_realistic, full_controlled)
    report = aggregate(raw_rows, state["completed_records"], protocol)
    full_params = EXPECTED_PARAMS
    mask_params = EXPECTED_PARAMS
    write_new_text(resolve_asset_path(ROOT / "wavelength_attribution_raw.csv"), csv_text(raw_rows, ["scene", "fold", "initialization", "domain", "analysis_family", "condition", "actual_missing_ratio", "full_oa", "mask_only_oa", "delta_lambda"]))
    write_new_text(resolve_asset_path(ROOT / "wavelength_attribution_fold_summary.csv"), csv_text(report["fold_summary"], ["family", "scene", "fold", "full_oa", "mask_only_oa", "delta_lambda"]))
    write_new_text(resolve_asset_path(ROOT / "wavelength_attribution_scene_summary.csv"), csv_text(report["scene_summary"], ["family", "scene", "full_oa_mean", "full_oa_sample_std", "mask_only_oa_mean", "mask_only_oa_sample_std", "delta_lambda_mean", "delta_lambda_sample_std"]))
    write_new_text(resolve_asset_path(ROOT / "wavelength_attribution_bootstrap.csv"), csv_text(report["bootstrap"], ["family", "equal_scene_delta_lambda", "ci95_low", "ci95_high", "full_better_folds"]))
    write_new_text(resolve_asset_path(ROOT / "wavelength_attribution_param_audit.csv"), csv_text([
        {"variant": "full_descriptor", "trainable_parameters": full_params, "difference_from_full": 0, "percent_difference_from_full": 0.0},
        {"variant": "mask_only_descriptor", "trainable_parameters": mask_params, "difference_from_full": mask_params - full_params, "percent_difference_from_full": 100.0 * (mask_params - full_params) / full_params},
    ], ["variant", "trainable_parameters", "difference_from_full", "percent_difference_from_full"]))
    write_new_text(resolve_asset_path(ROOT / "wavelength_attribution_report.md"), report_markdown(report, full_params, mask_params))
    write_new_json(resolve_asset_path(ROOT / "evaluation_complete.json"), {"status": report["status"], "decision": report["decision"], "records": len(state["completed_records"]), "test_metrics_opened": True, "input_manifest_sha256": sha256_file(input_path)})
    print(json.dumps({"status": report["status"], "decision": report["decision"], "clean_equivalence": report["clean_equivalence"]}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.preflight_only == args.evaluate or (args.preflight_only and args.resume):
        parser.error("Choose exactly one of --preflight-only or --evaluate")
    if args.preflight_only:
        preflight()
    else:
        evaluate(resume=args.resume)


if __name__ == "__main__":
    main()
