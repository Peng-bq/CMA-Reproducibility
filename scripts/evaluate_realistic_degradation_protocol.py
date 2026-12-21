"""Evaluate frozen CMA-v1 and matched B0 on a sealed wavelength-mask protocol.

The protocol manifest must already be sealed.  This evaluator verifies its
semantic hash and all 27 frozen source records before opening any test patch.
It writes only new final-evidence artifacts and can resume only against the
same evaluation-input manifest.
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
from torch.utils.data import Dataset

import evaluate_cma_v1_spatial_replication as primary
from lambda_mamba.models.conditional_missingness_adapter import ConditionalMissingnessAdapter
from run_conditional_missingness_adapter import evaluate_adapter, evaluate_base, load_legacy_checkpoint
from run_phase10_sensor_response import make_loader, move_view, seed_everything


PROJECT_ROOT = workspace_root()
EXPECTED_PROTOCOL_VERSION = "cma_v1_realistic_degradation_v1"
EXPECTED_PROTOCOL_SHA256 = "05e01ba29525f5f0d690a42123bfe4ca9ffa82604b988f92816ec028a3d364bc"
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20260915


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_state(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_new(path: Path, content: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite final-evidence artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


class FixedWavelengthMaskDataset(Dataset):
    """Apply one sealed fixed-grid validity mask without reading labels itself."""

    def __init__(self, base: Dataset, mask_indices: list[int], condition_id: str) -> None:
        self.base = base
        self.mask_indices = tuple(int(index) for index in mask_indices)
        self.condition_id = condition_id
        if not self.mask_indices or min(self.mask_indices) < 0:
            raise ValueError("Mask indices must be non-empty and non-negative")

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = dict(self.base[index])
        x = item["x"].clone()
        valid = item["band_valid_mask"].clone()
        if max(self.mask_indices) >= x.shape[0] or x.shape[0] != valid.numel():
            raise ValueError("Sealed mask is incompatible with the canonical sample grid")
        masked = torch.as_tensor(self.mask_indices, dtype=torch.long)
        valid.index_fill_(0, masked, False)
        if int(valid.sum()) < 8:
            raise ValueError("Sealed mask leaves fewer than eight observed bands")
        x.index_fill_(0, masked, 0.0)
        item["x"] = x
        item["band_valid_mask"] = valid
        item["sample_id"] = f"{item['sample_id']}:sealed:{self.condition_id}"
        item["corruption_representation"] = "canonical_grid_normalized_zero_fill"
        return item


def validate_protocol(path: Path) -> tuple[dict[str, Any], dict[tuple[str, str], dict[str, Any]]]:
    protocol = read_json(path)
    claimed = protocol.pop("manifest_sha256", None)
    actual = canonical_sha256(protocol)
    protocol["manifest_sha256"] = claimed
    if claimed != EXPECTED_PROTOCOL_SHA256 or claimed != actual:
        raise ValueError(f"Protocol hash mismatch: expected {EXPECTED_PROTOCOL_SHA256}, got {claimed}/{actual}")
    if protocol.get("protocol_version") != EXPECTED_PROTOCOL_VERSION:
        raise ValueError("Unexpected protocol version")
    if protocol.get("status") != "SEALED_BEFORE_REALISTIC_DEGRADATION_TEST":
        raise ValueError("Protocol is not sealed before test")
    if protocol.get("test_metrics_opened") is not False:
        raise ValueError("Protocol records test metrics before seal")
    lock = protocol.get("method_lock", {})
    if lock != {
        "method": "CMA-v1",
        "bottleneck_dim": 16,
        "descriptor": "unchanged mask plus wavelength geometry descriptor",
        "hard_clean_safe_gate": "unchanged",
        "training_mixture": {"clean": 0.85, "random_drop_30": 0.075, "contiguous_drop_20": 0.075},
        "hyperparameter_tuning_for_new_degradations": False,
    }:
        raise ValueError("CMA-v1 method lock differs from the approved protocol")
    masks: dict[tuple[str, str], dict[str, Any]] = {}
    if len(protocol.get("scenes", [])) != 3:
        raise ValueError("Expected exactly three protocol scenes")
    for scene in protocol["scenes"]:
        conditions = scene.get("conditions", [])
        if len(conditions) != 5:
            raise ValueError(f"Expected five sealed conditions for {scene.get('scene')}")
        for condition in conditions:
            key = (scene["scene_key"], condition["degradation_condition"])
            if key in masks:
                raise ValueError(f"Duplicate protocol condition: {key}")
            indices = condition["masked_band_indices_0_based"]
            wavelengths = condition["masked_wavelengths_nm"]
            if len(indices) != condition["masked_band_count"] or len(wavelengths) != len(indices):
                raise ValueError(f"Mask size mismatch: {key}")
            if sorted(indices) != indices or len(set(indices)) != len(indices):
                raise ValueError(f"Mask indices are not sorted and unique: {key}")
            if not condition.get("deterministic") or condition.get("random_seed") is not None:
                raise ValueError(f"Protocol condition is not deterministic: {key}")
            masks[key] = {**condition, "scene": scene["scene"], "sensor": scene["sensor"]}
    return protocol, masks


def source_key(source: dict[str, Any]) -> tuple[str, str, int]:
    key = source["key"]
    return str(key["scene"]), str(key["fold"]), int(key["initialization"])


def validate_frozen_sources(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    source_meta = protocol["primary_frozen_source"]
    source_path = resolve_asset_path(source_meta["path"])
    if not source_path.is_file() or sha256_file(source_path) != source_meta["sha256"]:
        raise ValueError("Primary sealed source manifest differs from the protocol seal")
    sealed = read_json(source_path)
    if sealed.get("protocol") != "cma_v1_independent_spatial_replication_one_time_sealed_test":
        raise ValueError("Unexpected primary source protocol")
    if len(sealed.get("sources", [])) != 27 or source_meta.get("sources") != 27:
        raise ValueError("Expected 27 frozen fold-initialization sources")
    split_manifest, _ = primary.verify_preregistration()
    sources = primary.collect_sources(split_manifest)
    recorded = {
        (str(item["scene"]), str(item["fold"]), int(item["initialization"])): item
        for item in sealed["sources"]
    }
    observed = {source_key(source) for source in sources}
    if observed != set(recorded) or len(observed) != 27:
        raise ValueError("Current 27-source matrix differs from the sealed source manifest")
    for source in sources:
        key = source_key(source)
        fresh = primary.source_manifest(source)
        if fresh != recorded[key]:
            raise ValueError(f"Frozen source hash/path mismatch: {key}")
    return sources


@torch.no_grad()
def verify_frozen_backbone_identity(
    b0: torch.nn.Module,
    cma: ConditionalMissingnessAdapter,
) -> dict[str, Any]:
    """Verify that the independently evaluated B0 is the adapter's frozen base.

    Two independently instantiated CenterMamba objects can differ by a few
    CUDA rounding units despite bit-identical states.  The clean-safe property
    itself must therefore compare the frozen base path and gated path inside
    one CMA instance, while this check binds that instance to the separately
    evaluated B0 checkpoint exactly.
    """
    b0_state = b0.state_dict()
    backbone_state = cma.backbone.state_dict()
    b0_keys = tuple(b0_state.keys())
    backbone_keys = tuple(backbone_state.keys())
    matching_keys = b0_keys == backbone_keys
    mismatch_keys: list[str] = []
    max_abs_difference = 0.0
    if matching_keys:
        for key in b0_keys:
            reference = b0_state[key]
            candidate = backbone_state[key]
            if not torch.equal(reference, candidate):
                mismatch_keys.append(key)
                if reference.is_floating_point() or reference.is_complex():
                    max_abs_difference = max(
                        max_abs_difference,
                        float((reference - candidate).abs().max().item()),
                    )
                else:
                    max_abs_difference = float("inf")
    else:
        mismatch_keys = ["<state_dict_keys>"]
        max_abs_difference = float("inf")
    return {
        "frozen_b0_backbone_state_exact": matching_keys and not mismatch_keys,
        "frozen_b0_backbone_state_max_abs_difference": max_abs_difference,
        "frozen_b0_backbone_state_mismatch_keys": mismatch_keys,
    }


@torch.no_grad()
def clean_equivalence_audit(
    b0: torch.nn.Module,
    cma: ConditionalMissingnessAdapter,
    clean: Dataset,
    config: dict[str, Any],
    device: torch.device,
    initialization: int,
) -> dict[str, Any]:
    b0.eval()
    cma.eval()
    backbone_identity = verify_frozen_backbone_identity(b0, cma)
    mismatch = 0
    max_diff = 0.0
    gate_max = 0.0
    output_max = 0.0
    samples = 0
    for batch in make_loader(clean, config, shuffle=False, seed=initialization):
        x, wavelength, mask, _ = move_view(batch, device)
        # This is the unchanged frozen B0 path inside CMA.  It is bound to the
        # independently evaluated B0 checkpoint by ``backbone_identity``.
        b0_logits = cma.backbone(x)
        cma_logits, diagnostics = cma(x, mask, wavelength, return_diagnostics=True)
        mismatch += int((b0_logits.argmax(dim=-1) != cma_logits.argmax(dim=-1)).sum().item())
        max_diff = max(max_diff, float((b0_logits - cma_logits).abs().max().item()))
        gate_max = max(gate_max, float(diagnostics.gate.abs().max().item()))
        output_max = max(output_max, float(diagnostics.adapter_output_norm.abs().max().item()))
        samples += len(x)
    result = {
        **backbone_identity,
        "samples": samples,
        "clean_prediction_mismatch": mismatch,
        "max_clean_logit_difference": max_diff,
        "clean_gate_max": gate_max,
        "gated_adapter_output_norm_max": output_max,
    }
    result["status"] = "PASS" if (
        backbone_identity["frozen_b0_backbone_state_exact"]
        and mismatch == 0 and max_diff == 0.0 and gate_max == 0.0 and output_max == 0.0
    ) else "FAIL"
    return result


def load_models(source: dict[str, Any], clean: Dataset, device: torch.device) -> tuple[torch.nn.Module, ConditionalMissingnessAdapter]:
    classes = int(source["data"]["num_classes"])
    in_features = int(clean[0]["x"].shape[0])
    b0, payload = load_legacy_checkpoint(
        source["clean_checkpoint"], in_features=in_features, hidden_dim=64,
        num_classes=classes, expected_split_sha256=source["split_sha256"], device=device,
    )
    if int(payload.get("step", -1)) != primary.STEP:
        raise ValueError("B0 checkpoint is not the frozen primary step")
    backbone, _ = load_legacy_checkpoint(
        source["clean_checkpoint"], in_features=in_features, hidden_dim=64,
        num_classes=classes, expected_split_sha256=source["split_sha256"], device=device,
    )
    cma = ConditionalMissingnessAdapter(backbone, feature_dim=64, bottleneck_dim=16, include_wavelength=True).to(device)
    cma_payload = torch.load(source["adapter_checkpoint"], map_location="cpu")
    if cma_payload.get("split_sha256") != source["split_sha256"] or int(cma_payload.get("step", -1)) != primary.STEP:
        raise ValueError("CMA checkpoint does not match the frozen primary source")
    cma.load_state_dict(cma_payload["model"], strict=True)
    if cma.trainable_parameter_count() != 2417:
        raise ValueError("CMA parameter count differs from the frozen protocol")
    return b0, cma


def condition_records_for_source(source: dict[str, Any], masks: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    scene = source["key"]["scene"]
    records = [value for (scene_key, _), value in masks.items() if scene_key == scene]
    if len(records) != 5:
        raise ValueError(f"Expected five sealed conditions for source scene {scene}")
    return sorted(records, key=lambda item: (item["degradation_family"], item["degradation_condition"]))


def source_identifier(source: dict[str, Any]) -> str:
    scene, fold, initialization = source_key(source)
    return f"{scene}__{fold}__init_{initialization}"


def evaluate_source(
    source: dict[str, Any], masks: dict[tuple[str, str], dict[str, Any]], state: dict[str, Any], device: torch.device, persist
) -> dict[str, Any]:
    zero_fill, _, _ = primary.make_test_datasets(source)
    clean = zero_fill["clean"]
    config = primary.load_yaml(source["config_path"])
    classes = int(source["data"]["num_classes"])
    initialization = int(source["key"]["initialization"])
    seed_everything(initialization)
    b0, cma = load_models(source, clean, device)
    identifier = source_identifier(source)
    partial = state["partial"].setdefault(identifier, {"conditions": {}})
    if "clean_audit" not in partial:
        print(json.dumps({"event": "clean_audit_start", **source["key"]}), flush=True)
        partial["clean_audit"] = clean_equivalence_audit(b0, cma, clean, config, device, initialization)
        persist()
        print(json.dumps({"event": "clean_audit_complete", **partial["clean_audit"], **source["key"]}), flush=True)
    if partial["clean_audit"]["status"] != "PASS":
        raise RuntimeError(f"Clean-equivalence failure: {identifier}")
    for condition in condition_records_for_source(source, masks):
        name = condition["degradation_condition"]
        if name in partial["conditions"]:
            continue
        dataset = FixedWavelengthMaskDataset(clean, condition["masked_band_indices_0_based"], name)
        print(json.dumps({"event": "condition_start", "condition": name, **source["key"]}), flush=True)
        b0_result = evaluate_base(b0, dataset, config, device, classes, initialization)
        cma_result = evaluate_adapter(cma, dataset, config, device, classes, initialization)
        partial["conditions"][name] = {
            "protocol_condition": condition,
            "b0": b0_result,
            "cma": cma_result,
            "delta_oa": float(cma_result["oa"] - b0_result["oa"]),
        }
        persist()
        print(json.dumps({"event": "condition_complete", "condition": name, "b0_oa": b0_result["oa"], "cma_oa": cma_result["oa"], "delta_oa": cma_result["oa"] - b0_result["oa"], **source["key"]}), flush=True)
    del b0, cma
    torch.cuda.empty_cache()
    if len(partial["conditions"]) != 5:
        raise RuntimeError(f"Incomplete condition set: {identifier}")
    return {
        **source["key"],
        "split_sha256": source["split_sha256"],
        "test_samples": int(len(source["split"]["test"])),
        "clean_audit": partial["clean_audit"],
        "conditions": partial["conditions"],
    }


def analysis_family(condition: dict[str, Any]) -> str:
    if condition["degradation_family"] in {"atmospheric_absorption_style", "absorption_adjacent"}:
        return "absorption_related"
    return str(condition["degradation_family"])


def fold_value_map(records: list[dict[str, Any]]) -> dict[tuple[str, str, str], list[float]]:
    result: dict[tuple[str, str, str], list[float]] = {}
    for record in records:
        for condition in record["conditions"].values():
            key = (record["scene"], record["fold"], analysis_family(condition["protocol_condition"]))
            result.setdefault(key, []).append(float(condition["delta_oa"]))
    return result


def bootstrap_equal_scene_ci(fold_values: dict[tuple[str, str], list[float]]) -> tuple[float, float, float, int]:
    scenes = tuple(primary.SCENES)
    means_by_scene = {scene: np.asarray(fold_values[(scene, fold)], dtype=np.float64) for scene in scenes for fold in primary.FOLDS}
    point = float(statistics.mean(statistics.mean(means_by_scene[(scene, fold)]) for scene in scenes for fold in primary.FOLDS))
    # Point estimate must weight scenes equally rather than pooling all values.
    point = float(statistics.mean(statistics.mean(statistics.mean(means_by_scene[(scene, fold)]) for fold in primary.FOLDS) for scene in scenes))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
    for index in range(BOOTSTRAP_RESAMPLES):
        scene_means = []
        for scene in scenes:
            chosen = rng.integers(0, len(primary.FOLDS), size=len(primary.FOLDS))
            values = [statistics.mean(means_by_scene[(scene, primary.FOLDS[item])]) for item in chosen]
            scene_means.append(statistics.mean(values))
        samples[index] = statistics.mean(scene_means)
    fold_means = [statistics.mean(means_by_scene[(scene, fold)]) for scene in scenes for fold in primary.FOLDS]
    return point, float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975)), sum(value > 0 for value in fold_means)


def summarize(records: list[dict[str, Any]], protocol: dict[str, Any]) -> dict[str, Any]:
    if len(records) != 27:
        raise ValueError(f"Expected 27 fold-initialization records, got {len(records)}")
    expected = {(scene, fold, initialization) for scene in primary.SCENES for fold in primary.FOLDS for initialization in primary.INITIALIZATIONS}
    observed = {(record["scene"], record["fold"], int(record["initialization"])) for record in records}
    if observed != expected:
        raise ValueError("Evaluation record matrix is incomplete or duplicated")
    if not all(record["clean_audit"]["status"] == "PASS" for record in records):
        raise ValueError("A clean-equivalence audit failed")

    condition_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for record in records:
        for condition in record["conditions"].values():
            key = (record["scene"], condition["protocol_condition"]["degradation_family"], condition["protocol_condition"]["degradation_condition"])
            condition_groups.setdefault(key, []).append({"record": record, "condition": condition})
    condition_summaries = []
    fold_rows = []
    for (scene, family, condition_name), items in sorted(condition_groups.items()):
        if len(items) != 9:
            raise ValueError(f"Expected nine fold-init evaluations for {scene}/{condition_name}")
        by_fold = {fold: [item for item in items if item["record"]["fold"] == fold] for fold in primary.FOLDS}
        if any(len(value) != 3 for value in by_fold.values()):
            raise ValueError(f"Expected three initializations per fold for {scene}/{condition_name}")
        fold_deltas = {fold: statistics.mean(item["condition"]["delta_oa"] for item in values) for fold, values in by_fold.items()}
        b0_values = [item["condition"]["b0"]["oa"] for item in items]
        cma_values = [item["condition"]["cma"]["oa"] for item in items]
        ratios = {item["condition"]["protocol_condition"]["actual_missing_ratio"] for item in items}
        if len(ratios) != 1:
            raise ValueError("Masked ratio differs across fold-init evaluations of a sealed condition")
        condition_summaries.append({
            "scene": scene, "family": family, "condition": condition_name,
            "analysis_family": analysis_family(items[0]["condition"]["protocol_condition"]),
            "missing_ratio": float(next(iter(ratios))),
            "b0_oa_mean": float(statistics.mean(b0_values)), "b0_oa_sample_std": float(statistics.stdev(b0_values)),
            "cma_oa_mean": float(statistics.mean(cma_values)), "cma_oa_sample_std": float(statistics.stdev(cma_values)),
            "delta_oa_mean": float(statistics.mean(item["condition"]["delta_oa"] for item in items)),
            "delta_oa_sample_std": float(statistics.stdev(item["condition"]["delta_oa"] for item in items)),
            "fold_deltas": fold_deltas,
        })
        for fold, delta in fold_deltas.items():
            fold_rows.append({"level": "fold", "scene": scene, "family": family, "condition": condition_name, "fold": fold, "delta_oa": delta})

    family_summary: list[dict[str, Any]] = []
    for family in ("absorption_related", "spectral_edge", "irregular_sensor_style"):
        fold_values: dict[tuple[str, str], list[float]] = {}
        for scene in primary.SCENES:
            for fold in primary.FOLDS:
                eligible = [entry for entry in condition_summaries if entry["scene"] == scene and entry["analysis_family"] == family]
                if not eligible:
                    raise ValueError(f"No sealed {family} conditions for {scene}")
                fold_values[(scene, fold)] = [entry["fold_deltas"][fold] for entry in eligible]
        mean, low, high, positive = bootstrap_equal_scene_ci(fold_values)
        scene_means = {scene: float(statistics.mean(statistics.mean(fold_values[(scene, fold)]) for fold in primary.FOLDS)) for scene in primary.SCENES}
        family_summary.append({
            "family": family, "equal_scene_mean_delta_oa": mean,
            "bootstrap_ci95": [low, high], "positive_folds": positive,
            "scene_mean_delta_oa": scene_means,
        })

    # Average the three protocol families inside every fold before overall inference.
    fold_values = {}
    for scene in primary.SCENES:
        for fold in primary.FOLDS:
            components = []
            for family in ("absorption_related", "spectral_edge", "irregular_sensor_style"):
                entry = next(item for item in family_summary if item["family"] == family)
                # Reconstruct from condition-level fold results to avoid a test-result-dependent weighting rule.
                eligible = [item for item in condition_summaries if item["scene"] == scene and item["analysis_family"] == family]
                components.append(statistics.mean(item["fold_deltas"][fold] for item in eligible))
            fold_values[(scene, fold)] = components
    overall_mean, overall_low, overall_high, overall_positive = bootstrap_equal_scene_ci(fold_values)
    realistic_scene_means = {scene: float(statistics.mean(statistics.mean(fold_values[(scene, fold)]) for fold in primary.FOLDS)) for scene in primary.SCENES}
    positive_families = sum(item["equal_scene_mean_delta_oa"] > 0 for item in family_summary)
    clean_passes = sum(record["clean_audit"]["status"] == "PASS" for record in records)
    if clean_passes != 27:
        decision = "NO-GO FOR REALISTIC CLAIM"
    elif positive_families >= 2 and all(value >= 0 for value in realistic_scene_means.values()) and overall_positive >= 7:
        decision = "STRONG PASS"
    elif overall_mean > 0 and overall_positive >= 6:
        decision = "PASS"
    elif overall_mean < 0 and sum(value < 0 for value in realistic_scene_means.values()) >= 2:
        decision = "NO-GO FOR REALISTIC CLAIM"
    else:
        decision = "HOLD"
    return {
        "status": "COMPLETE_REALISTIC_DEGRADATION_EVALUATION",
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": protocol["manifest_sha256"],
        "test_metrics_opened": True,
        "inference_unit": "spatial fold after averaging three initialization seeds",
        "clean_equivalence_passes": f"{clean_passes}/27 fold-initialization evaluations",
        "condition_summaries": condition_summaries,
        "family_summaries": family_summary,
        "overall": {
            "equal_scene_mean_delta_oa": overall_mean,
            "bootstrap_ci95": [overall_low, overall_high],
            "positive_folds": overall_positive,
            "realistic_family_scene_mean_delta_oa": realistic_scene_means,
        },
        "decision": decision,
        "records": records,
        "fold_rows": fold_rows,
    }


def csv_text(rows: list[dict[str, Any]], columns: list[str]) -> str:
    from io import StringIO
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def result_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for record in report["records"]:
        audit = record["clean_audit"]
        for condition in record["conditions"].values():
            protocol = condition["protocol_condition"]
            rows.append({
                "scene": record["scene"], "fold": record["fold"], "initialization": record["initialization"],
                "degradation_family": protocol["degradation_family"], "degradation_condition": protocol["degradation_condition"],
                "actual_missing_ratio": protocol["actual_missing_ratio"], "masked_band_count": protocol["masked_band_count"],
                "b0_oa": condition["b0"]["oa"], "cma_oa": condition["cma"]["oa"], "delta_oa": condition["delta_oa"],
                "clean_exact_pass": audit["status"], "clean_prediction_mismatch": audit["clean_prediction_mismatch"],
                "max_clean_logit_difference": audit["max_clean_logit_difference"], "clean_gate_max": audit["clean_gate_max"],
                "gated_adapter_output_norm_max": audit["gated_adapter_output_norm_max"],
            })
    return rows


def markdown_summary(report: dict[str, Any]) -> str:
    lines = [
        "# CMA-v1 Realistic Degradation and Unseen Corruption-Family Evaluation",
        "",
        f"**Decision: {report['decision']}**",
        "",
        f"Protocol: `{report['protocol_version']}`; sealed SHA-256: `{report['protocol_sha256']}`.",
        "",
        "## Scope and Statistical Unit",
        "",
        "All model and mask choices were frozen before test opening. The 27 fold-initialization evaluations are averaged within each spatial fold; paired inference uses nine spatial folds, not 27 independent seed-level observations.",
        "",
        f"Exact clean-equivalence: **{report['clean_equivalence_passes']} PASS**. Every audit requires zero prediction mismatch, zero maximum clean-logit difference, zero clean gate, and zero gated adapter output.",
        "",
        "## Per-Condition Results",
        "",
        "| Scene | Family | Condition | Missing ratio | B0 OA | CMA OA | Delta OA (pp) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for item in report["condition_summaries"]:
        lines.append(
            f"| {item['scene']} | {item['family']} | {item['condition']} | {100*item['missing_ratio']:.2f}% | "
            f"{100*item['b0_oa_mean']:.2f} | {100*item['cma_oa_mean']:.2f} | {100*item['delta_oa_mean']:+.2f} |"
        )
    lines.extend(["", "## Family-Level Paired Inference", "", "| Analysis family | Equal-scene Delta OA (pp) | 95% bootstrap CI (pp) | Positive folds |", "|---|---:|---:|---:|"])
    for item in report["family_summaries"]:
        low, high = item["bootstrap_ci95"]
        lines.append(f"| {item['family']} | {100*item['equal_scene_mean_delta_oa']:+.2f} | [{100*low:+.2f}, {100*high:+.2f}] | {item['positive_folds']}/9 |")
    overall = report["overall"]
    lines.extend([
        "", "## Overall Realistic-Family Aggregate", "",
        f"The pre-specified equal-family aggregate is {100*overall['equal_scene_mean_delta_oa']:+.2f} pp, 95% bootstrap CI [{100*overall['bootstrap_ci95'][0]:+.2f}, {100*overall['bootstrap_ci95'][1]:+.2f}] pp, with {overall['positive_folds']}/9 positive spatial folds.",
        "",
        "## Separation From Earlier Unseen-Severity Evidence", "",
        "Earlier unseen-severity evidence concerns Random-10, Random-50, Contiguous-10, and Contiguous-30: these are held-out severities within two training-time corruption families. The present protocol instead evaluates held-out corruption families: physically defined absorption-related masks, spectral-edge masks, and deterministic synthetic irregular sensor-style block dropout. The two forms of held-out evidence are not pooled or described as the same test.",
        "",
        "Absorption-related masks are reported at their actual scene-specific missing ratios. They are physically defined and intentionally not severity-matched across sensors.",
        "",
    ])
    return "\n".join(lines)


def evaluation_input_payload(protocol_path: Path, protocol: dict[str, Any], sources: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "status": "SEALED_BEFORE_REALISTIC_DEGRADATION_TEST",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_path": str(protocol_path),
        "protocol_sha256": protocol["manifest_sha256"],
        "evaluator_path": str(Path(__file__).resolve()),
        "evaluator_sha256": sha256_file(Path(__file__).resolve()),
        "test_metrics_opened": False,
        "sources": [primary.source_manifest(source) for source in sources],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=resolve_asset_path("final_evidence/realistic_degradation/realistic_degradation_protocol_manifest.json"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    protocol_path = args.protocol if args.protocol.is_absolute() else resolve_asset_path(PROJECT_ROOT / args.protocol)
    protocol, masks = validate_protocol(protocol_path)
    sources = validate_frozen_sources(protocol)
    input_payload = evaluation_input_payload(protocol_path, protocol, sources)
    if args.preflight_only:
        print(json.dumps({"status": "PASS", "test_metrics_opened": False, "protocol_sha256": protocol["manifest_sha256"], "sources": len(sources), "conditions": len(masks)}, indent=2))
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Frozen realistic-degradation evaluation requires CUDA")

    run_dir = args.run_dir if args.run_dir.is_absolute() else resolve_asset_path(PROJECT_ROOT / args.run_dir)
    input_path = run_dir / "sealed_evaluation_input_manifest.json"
    state_path = run_dir / "resume_state.json"
    output_dir = protocol_path.parent
    final_paths = (
        output_dir / "realistic_degradation_results.csv",
        output_dir / "realistic_degradation_fold_summary.csv",
        output_dir / "realistic_degradation_summary.md",
    )
    if args.resume:
        if not input_path.is_file() or not state_path.is_file():
            raise FileNotFoundError("Resume requires the immutable evaluation input manifest and state")
        frozen = read_json(input_path)
        if {key: frozen.get(key) for key in input_payload if key != "created_utc"} != {key: input_payload.get(key) for key in input_payload if key != "created_utc"}:
            raise ValueError("Evaluation protocol, source files, or evaluator code changed; resume is forbidden")
        state = read_json(state_path)
        if state.get("input_manifest_sha256") != sha256_file(input_path):
            raise ValueError("Resume state does not match the sealed evaluation input")
    else:
        if run_dir.exists():
            raise FileExistsError(f"Refusing to reuse an evaluation directory: {run_dir}")
        if any(path.exists() for path in final_paths):
            raise FileExistsError("Formal realistic-degradation output already exists; refusing to overwrite")
        run_dir.mkdir(parents=True, exist_ok=False)
        input_payload["path"] = str(input_path)
        write_state(input_path, input_payload)
        state = {"input_manifest_sha256": sha256_file(input_path), "partial": {}, "completed_records": []}
        write_state(state_path, state)

    completed = {source_identifier({"key": record}): record for record in state["completed_records"]}
    device = torch.device("cuda")
    for index, source in enumerate(sources, start=1):
        identifier = source_identifier(source)
        if identifier in completed:
            continue

        def persist() -> None:
            write_state(state_path, state)

        print(json.dumps({"event": "source_start", "index": index, "total": 27, **source["key"]}), flush=True)
        record = evaluate_source(source, masks, state, device, persist)
        state["completed_records"].append(record)
        state["partial"].pop(identifier, None)
        write_state(state_path, state)

    report = summarize(state["completed_records"], protocol)
    write_new(output_dir / "realistic_degradation_results.csv", csv_text(result_rows(report), [
        "scene", "fold", "initialization", "degradation_family", "degradation_condition", "actual_missing_ratio", "masked_band_count",
        "b0_oa", "cma_oa", "delta_oa", "clean_exact_pass", "clean_prediction_mismatch", "max_clean_logit_difference", "clean_gate_max", "gated_adapter_output_norm_max",
    ]))
    fold_rows = list(report["fold_rows"])
    for item in report["family_summaries"]:
        fold_rows.append({"level": "family", "scene": "equal_scene", "family": item["family"], "condition": "all_sealed_conditions", "fold": "", "delta_oa": item["equal_scene_mean_delta_oa"], "ci95_low": item["bootstrap_ci95"][0], "ci95_high": item["bootstrap_ci95"][1], "positive_folds": item["positive_folds"]})
    write_new(output_dir / "realistic_degradation_fold_summary.csv", csv_text(fold_rows, ["level", "scene", "family", "condition", "fold", "delta_oa", "ci95_low", "ci95_high", "positive_folds"]))
    write_new(output_dir / "realistic_degradation_summary.md", markdown_summary(report))
    write_new(run_dir / "evaluation_complete.json", json.dumps({"status": report["status"], "decision": report["decision"], "records": len(report["records"]), "test_metrics_opened": True}, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "decision": report["decision"], "records": len(report["records"]), "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
