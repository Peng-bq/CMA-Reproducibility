"""Seal, evaluate, and aggregate the CMA soft-preservation baseline.

Evaluation is unavailable until all 27 training units are complete.  A test
evaluation manifest is written and hashed before the soft-baseline test split
is opened.  Paired inference averages three initialization seeds within each
spatial fold and uses the resulting nine folds as the statistical units.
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

import evaluate_final_model_confirmation as final_evaluation
import evaluate_realistic_degradation_protocol as realistic
import run_final_model_confirmation_training as final_training
import run_soft_preservation_baseline as training
from lambda_mamba.models.ordinary_conditional_adapter import OrdinaryConditionalAdapter
from run_conditional_missingness_adapter import evaluate_adapter, evaluate_base, load_legacy_checkpoint
from run_phase10_sensor_response import make_loader, move_view, seed_everything


ROOT = training.ROOT
PROJECT_ROOT = training.PROJECT_ROOT
RESAMPLES = 100_000
BOOTSTRAP_SEED = 20260917
CONTROLLED = (
    "clean",
    "random_drop_30",
    "contiguous_drop_20",
    "random_drop_10",
    "random_drop_50",
    "contiguous_drop_10",
    "contiguous_drop_30",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _new_json(path: Path, payload: dict[str, Any]) -> None:
    _new(path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _replace_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _identifier(source: dict[str, Any]) -> str:
    return training._source_id(source)


def _validate_training(
    *, load_splits: bool = False
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = training._load_manifest()
    complete_path = resolve_asset_path(ROOT / "training_complete.json")
    if not complete_path.is_file():
        raise ValueError("Soft-preservation training has not been finalized")
    complete = _read(complete_path)
    if complete.get("status") != "SOFT_PRESERVATION_TRAINING_COMPLETE_TEST_NOT_OPENED":
        raise ValueError("Soft-preservation training is not complete")
    if complete.get("protocol_manifest_sha256") != manifest["manifest_sha256"]:
        raise ValueError("Training completion / protocol mismatch")
    if complete.get("test_metrics_used") is not False or complete.get("completed_units") != 27:
        raise ValueError("Training completion violated the no-test boundary or is incomplete")
    sources = training._sources_from_manifest(manifest, load_splits=load_splits)
    for source in sources:
        identifier = _identifier(source)
        unit = _read(training._unit_dir(source) / "training_complete.json")
        checkpoint = resolve_asset_path(unit["checkpoint"])
        if unit.get("checkpoint_sha256") != _sha256(checkpoint):
            raise ValueError(f"Soft checkpoint hash mismatch: {identifier}")
        if complete["checkpoint_sha256"].get(identifier) != unit["checkpoint_sha256"]:
            raise ValueError(f"Finalized checkpoint index mismatch: {identifier}")
    return manifest, sources


def _evaluation_manifest(manifest: dict[str, Any], sources: list[dict[str, Any]]) -> dict[str, Any]:
    evaluator = Path(__file__).resolve()
    protocol = resolve_asset_path(PROJECT_ROOT / "final_evidence/realistic_degradation/realistic_degradation_protocol_manifest.json")
    final_state = final_training.ROOT / "evaluation_state.json"
    if not protocol.is_file() or not final_state.is_file():
        raise FileNotFoundError("Frozen realistic protocol or final CMA evaluation state is missing")
    records = []
    for source in sources:
        checkpoint = training._unit_dir(source) / f"soft_preservation_mask_only_{training.STEP}.pt"
        records.append({
            "key": source["key"],
            "split_sha256": source["split_sha256"],
            "b0_checkpoint": {"path": str(resolve_asset_path(source["clean_checkpoint"]).relative_to(PROJECT_ROOT)),
                              "sha256": _sha256(resolve_asset_path(source["clean_checkpoint"]))},
            "soft_checkpoint": {"path": str(checkpoint.relative_to(PROJECT_ROOT)),
                                "sha256": _sha256(checkpoint)},
        })
    return {
        "status": "SEALED_BEFORE_SOFT_PRESERVATION_TEST_EVALUATION",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_version": training.PROTOCOL_VERSION,
        "training_manifest_sha256": manifest["manifest_sha256"],
        "test_metrics_opened": False,
        "inference_unit": "spatial fold after averaging three initialization seeds",
        "conditions": {
            "controlled": list(CONTROLLED),
            "realistic": "all five conditions in the frozen cma_v1_realistic_degradation_v1 protocol",
            "realistic_aggregation": "equal over absorption-related, spectral-edge, and irregular sensor-style families",
        },
        "realistic_protocol": {"path": str(protocol.relative_to(PROJECT_ROOT)),
                               "file_sha256": _sha256(protocol),
                               "required_manifest_sha256": "05e01ba29525f5f0d690a42123bfe4ca9ffa82604b988f92816ec028a3d364bc"},
        "existing_final_cma_state": {"path": str(final_state.relative_to(PROJECT_ROOT)),
                                     "sha256": _sha256(final_state)},
        "records": records,
        "code_sha256": {
            "evaluator": {"path": str(evaluator.relative_to(PROJECT_ROOT)), "sha256": _sha256(evaluator)},
            "training_runner": {"path": str(resolve_asset_path(training.__file__).resolve().relative_to(PROJECT_ROOT)),
                                "sha256": _sha256(resolve_asset_path(training.__file__).resolve())},
            "ordinary_adapter": {"path": "src/lambda_mamba/models/ordinary_conditional_adapter.py",
                                 "sha256": _sha256(resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/models/ordinary_conditional_adapter.py"))},
        },
    }


def _validate_seal() -> dict[str, Any]:
    path = resolve_asset_path(ROOT / "sealed_evaluation_manifest.json")
    document = _read(path)
    if document.get("status") != "SEALED_BEFORE_SOFT_PRESERVATION_TEST_EVALUATION":
        raise ValueError("Unexpected soft evaluation status")
    claimed = document.pop("manifest_sha256", None)
    if claimed != _canonical(document):
        raise ValueError("Soft evaluation semantic SHA-256 mismatch")
    document["manifest_sha256"] = claimed
    for item in document["code_sha256"].values():
        if _sha256(resolve_asset_path(PROJECT_ROOT / item["path"])) != item["sha256"]:
            raise ValueError(f"Evaluation code changed after seal: {item['path']}")
    protocol = resolve_asset_path(PROJECT_ROOT / document["realistic_protocol"]["path"])
    if _sha256(protocol) != document["realistic_protocol"]["file_sha256"]:
        raise ValueError("Realistic protocol file changed after seal")
    final_state = resolve_asset_path(PROJECT_ROOT / document["existing_final_cma_state"]["path"])
    if _sha256(final_state) != document["existing_final_cma_state"]["sha256"]:
        raise ValueError("Existing final CMA evaluation state changed after seal")
    return document


def seal() -> None:
    manifest, sources = _validate_training()
    path = resolve_asset_path(ROOT / "sealed_evaluation_manifest.json")
    if path.exists():
        document = _validate_seal()
        print(json.dumps({"status": "EXISTING_SEAL_VALID", "manifest_sha256": document["manifest_sha256"]}, indent=2))
        return
    document = _evaluation_manifest(manifest, sources)
    document["manifest_sha256"] = _canonical(document)
    _new_json(path, document)
    print(json.dumps({"status": "SEALED_TEST_NOT_OPENED", "manifest_sha256": document["manifest_sha256"],
                      "units": len(sources)}, indent=2))


def _load_models(source: dict[str, Any], clean, device: torch.device):
    classes = int(source["data"]["num_classes"])
    bands = int(clean[0]["x"].shape[0])
    base, _ = load_legacy_checkpoint(source["clean_checkpoint"], in_features=bands,
                                     hidden_dim=64, num_classes=classes,
                                     expected_split_sha256=source["split_sha256"], device=device)
    backbone, _ = load_legacy_checkpoint(source["clean_checkpoint"], in_features=bands,
                                         hidden_dim=64, num_classes=classes,
                                         expected_split_sha256=source["split_sha256"], device=device)
    soft = OrdinaryConditionalAdapter(backbone, feature_dim=64, bottleneck_dim=16,
                                      include_wavelength=False).to(device)
    checkpoint = training._unit_dir(source) / f"soft_preservation_mask_only_{training.STEP}.pt"
    payload = torch.load(checkpoint, map_location="cpu")
    expected = {
        "step": training.STEP,
        "split_sha256": source["split_sha256"],
        "hard_clean_safe_gate": False,
        "soft_preservation": "clean_kl_distillation",
        "distillation_temperature": training.TEMPERATURE,
        "distillation_weight": training.DISTILLATION_WEIGHT,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"Soft checkpoint metadata mismatch for {key}: {_identifier(source)}")
    soft.load_state_dict(payload["model"], strict=True)
    if soft.trainable_parameter_count() != training.EXPECTED_PARAMS:
        raise ValueError("Soft model parameter-budget drift")
    return base, soft


def _record(source: dict[str, Any], masks: dict[tuple[str, str], dict[str, Any]], device: torch.device) -> dict[str, Any]:
    zero, _, _ = final_evaluation.center_primary.make_test_datasets(source)
    clean = zero["clean"]
    config = final_evaluation.center_primary.load_yaml(source["config_path"])
    seed = int(source["key"]["initialization"])
    classes = int(source["data"]["num_classes"])
    seed_everything(seed)
    base, soft = _load_models(source, clean, device)
    audit = training._clean_audit(soft, clean, config, device, seed, classes)
    conditions: dict[str, Any] = {}
    for name in CONTROLLED:
        family = "clean" if name == "clean" else ("seen" if name in {"random_drop_30", "contiguous_drop_20"} else "unseen_severity")
        conditions[name] = {
            "domain": "controlled",
            "family": family,
            "b0": evaluate_base(base, zero[name], config, device, classes, seed),
            "soft_preservation": evaluate_adapter(soft, zero[name], config, device, classes, seed),
        }
    for item in realistic.condition_records_for_source(source, masks):
        name = str(item["degradation_condition"])
        dataset = realistic.FixedWavelengthMaskDataset(clean, item["masked_band_indices_0_based"], name)
        conditions[name] = {
            "domain": "realistic",
            "family": realistic.analysis_family(item),
            "actual_missing_ratio": item["actual_missing_ratio"],
            "b0": evaluate_base(base, dataset, config, device, classes, seed),
            "soft_preservation": evaluate_adapter(soft, dataset, config, device, classes, seed),
        }
    del base, soft
    torch.cuda.empty_cache()
    return {"key": source["key"], "split_sha256": source["split_sha256"],
            "test_samples": len(clean), "clean_audit": audit, "conditions": conditions}


def _family_value(record: dict[str, Any], model: str, family: str) -> float:
    if family == "realistic_overall":
        grouped: dict[str, list[float]] = {}
        for condition in record["conditions"].values():
            if condition["domain"] == "realistic":
                grouped.setdefault(condition["family"], []).append(float(condition[model]["oa"]))
        if set(grouped) != {"absorption_related", "spectral_edge", "irregular_sensor_style"}:
            raise ValueError("Unexpected realistic-family set")
        return statistics.mean(statistics.mean(values) for values in grouped.values())
    values = [float(condition[model]["oa"]) for condition in record["conditions"].values()
              if condition["family"] == family]
    return statistics.mean(values)


def _bootstrap(values: list[float], seed: int) -> tuple[float, float, float, int]:
    vector = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(vector), size=(RESAMPLES, len(vector)))
    means = vector[indices].mean(axis=1)
    return float(vector.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)), int((vector > 0).sum())


def _aggregate(state: dict[str, Any], sealed: dict[str, Any]) -> None:
    soft_records = state["records"]
    final_state = _read(resolve_asset_path(PROJECT_ROOT / sealed["existing_final_cma_state"]["path"]))
    cma_records = final_state["center_records"]
    fold_rows: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    clean_rows: list[dict[str, Any]] = []
    for identifier, record in sorted(soft_records.items()):
        matched = cma_records[identifier]
        if matched["split_sha256"] != record["split_sha256"]:
            raise ValueError(f"CMA/soft split mismatch: {identifier}")
        key = record["key"]
        clean = record["clean_audit"]
        clean_rows.append({"scene": key["scene"], "fold": key["fold"], "initialization": key["initialization"], **clean})
        for condition_name, condition in record["conditions"].items():
            cma = matched["conditions"][condition_name]["mask_only"]
            for model, metrics in (("b0", condition["b0"]), ("soft_preservation", condition["soft_preservation"]), ("hard_gate_cma", cma)):
                raw_rows.append({"scene": key["scene"], "fold": key["fold"], "initialization": key["initialization"],
                                 "domain": condition["domain"], "family": condition["family"],
                                 "condition": condition_name, "model": model,
                                 "oa": metrics["oa"], "aa": metrics["aa"], "macro_f1": metrics["macro_f1"],
                                 "kappa": metrics["kappa"], "loss": metrics["loss"]})
    records_by_fold: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in soft_records.values():
        records_by_fold.setdefault((record["key"]["scene"], record["key"]["fold"]), []).append(record)
    for (scene, fold), records in sorted(records_by_fold.items()):
        if len(records) != 3:
            raise ValueError(f"Expected three seeds for {scene}/{fold}")
        for family in ("seen", "unseen_severity", "realistic_overall"):
            b0 = statistics.mean(_family_value(record, "b0", family) for record in records)
            soft = statistics.mean(_family_value(record, "soft_preservation", family) for record in records)
            cma_values = []
            for record in records:
                matched = cma_records[_identifier({"key": record["key"]})]
                cma_values.append(_family_value(matched, "mask_only", family))
            cma = statistics.mean(cma_values)
            fold_rows.append({"scene": scene, "fold": fold, "family": family,
                              "b0_oa": b0, "soft_oa": soft, "hard_gate_cma_oa": cma,
                              "soft_minus_b0": soft - b0, "cma_minus_soft": cma - soft,
                              "cma_minus_b0": cma - b0})
    summary_rows = []
    for index, family in enumerate(("seen", "unseen_severity", "realistic_overall")):
        rows = [row for row in fold_rows if row["family"] == family]
        soft = _bootstrap([row["soft_minus_b0"] for row in rows], BOOTSTRAP_SEED + index)
        cma_soft = _bootstrap([row["cma_minus_soft"] for row in rows], BOOTSTRAP_SEED + 10 + index)
        cma_b0 = _bootstrap([row["cma_minus_b0"] for row in rows], BOOTSTRAP_SEED + 20 + index)
        summary_rows.append({"family": family,
                             "soft_minus_b0_pp": 100 * soft[0], "soft_ci95_low_pp": 100 * soft[1],
                             "soft_ci95_high_pp": 100 * soft[2], "soft_positive_folds": f"{soft[3]}/9",
                             "cma_minus_soft_pp": 100 * cma_soft[0], "cma_soft_ci95_low_pp": 100 * cma_soft[1],
                             "cma_soft_ci95_high_pp": 100 * cma_soft[2], "cma_positive_vs_soft_folds": f"{cma_soft[3]}/9",
                             "cma_minus_b0_pp": 100 * cma_b0[0], "cma_b0_ci95_low_pp": 100 * cma_b0[1],
                             "cma_b0_ci95_high_pp": 100 * cma_b0[2], "cma_positive_vs_b0_folds": f"{cma_b0[3]}/9"})
    _write_csv(resolve_asset_path(ROOT / "soft_preservation_raw.csv"), raw_rows)
    _write_csv(resolve_asset_path(ROOT / "soft_preservation_fold_summary.csv"), fold_rows)
    _write_csv(resolve_asset_path(ROOT / "soft_preservation_paired_summary.csv"), summary_rows)
    _write_csv(resolve_asset_path(ROOT / "soft_preservation_clean_drift.csv"), clean_rows)
    exact = sum(bool(row["exact_equivalence"]) for row in clean_rows)
    pooled_mismatches = sum(int(row["clean_prediction_mismatches"]) for row in clean_rows)
    pooled_samples = sum(int(row["samples"]) for row in clean_rows)
    lines = ["# CMA Soft-Preservation Baseline", "",
             f"Protocol: `{training.PROTOCOL_VERSION}`; evaluation seal: `{sealed['manifest_sha256']}`.", "",
             "Three initialization seeds are averaged within each spatial fold; paired inference uses nine folds.", "",
             "## Clean preservation", "",
             f"- Exact clean equivalence: **{exact}/27**.",
             f"- Pooled clean prediction mismatch: **{pooled_mismatches}/{pooled_samples} ({100 * pooled_mismatches / pooled_samples:.2f}%)**.", "",
             "## Paired fold inference", "",
             "| Family | Soft - B0 (pp) | 95% CI | Positive folds | Hard CMA - Soft (pp) | 95% CI | CMA-positive folds |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary_rows:
        lines.append(f"| {row['family']} | {row['soft_minus_b0_pp']:+.2f} | [{row['soft_ci95_low_pp']:+.2f}, {row['soft_ci95_high_pp']:+.2f}] | {row['soft_positive_folds']} | {row['cma_minus_soft_pp']:+.2f} | [{row['cma_soft_ci95_low_pp']:+.2f}, {row['cma_soft_ci95_high_pp']:+.2f}] | {row['cma_positive_vs_soft_folds']} |")
    lines.extend(["", "## Interpretation", "",
                  "This is a mechanism control. Soft distillation can reduce clean drift but cannot provide CMA's structural exact-equivalence guarantee. Robustness comparisons must be interpreted jointly with the measured clean mismatch, not as an unconstrained OA contest.", ""])
    _new(resolve_asset_path(ROOT / "soft_preservation_summary.md"), "\n".join(lines))
    _new_json(resolve_asset_path(ROOT / "evaluation_complete.json"), {"status": "COMPLETE_SOFT_PRESERVATION_EVALUATION",
                                                   "evaluation_manifest_sha256": sealed["manifest_sha256"],
                                                   "records": len(soft_records), "exact_clean_equivalence": f"{exact}/27",
                                                   "test_metrics_opened": True})


def evaluate(resume: bool) -> None:
    _, sources = _validate_training(load_splits=True)
    sealed = _validate_seal()
    seal_hash = _sha256(resolve_asset_path(ROOT / "sealed_evaluation_manifest.json"))
    state_path = resolve_asset_path(ROOT / "evaluation_state.json")
    if state_path.exists():
        if not resume:
            raise FileExistsError("Evaluation state exists; use --resume")
        state = _read(state_path)
    else:
        state = {"status": "SOFT_PRESERVATION_EVALUATION_IN_PROGRESS",
                 "evaluation_manifest_file_sha256": seal_hash,
                 "test_metrics_opened": True, "records": {}}
        _new_json(state_path, state)
    if state.get("evaluation_manifest_file_sha256") != seal_hash:
        raise ValueError("Evaluation state / sealed manifest mismatch")
    protocol, masks = realistic.validate_protocol(resolve_asset_path(PROJECT_ROOT / sealed["realistic_protocol"]["path"]))
    if protocol.get("manifest_sha256") != sealed["realistic_protocol"]["required_manifest_sha256"]:
        raise ValueError("Realistic protocol semantic hash mismatch")
    device = torch.device("cuda")
    for index, source in enumerate(sources, 1):
        identifier = _identifier(source)
        if identifier in state["records"]:
            continue
        print(json.dumps({"event": "soft_evaluation_start", "index": index, "total": 27,
                          **source["key"]}), flush=True)
        state["records"][identifier] = _record(source, masks, device)
        _replace_json(state_path, state)
        print(json.dumps({"event": "soft_evaluation_complete", "index": index, "total": 27,
                          **source["key"]}), flush=True)
    if len(state["records"]) != 27:
        raise RuntimeError("Soft evaluation matrix is incomplete")
    _aggregate(state, sealed)
    state["status"] = "COMPLETE_SOFT_PRESERVATION_EVALUATION"
    _replace_json(state_path, state)
    print(json.dumps({"status": state["status"], "records": len(state["records"])}, indent=2))


def preflight() -> None:
    manifest, sources = _validate_training()
    seal_path = resolve_asset_path(ROOT / "sealed_evaluation_manifest.json")
    payload = {"status": "PREFLIGHT_PASS_TRAINING_COMPLETE", "training_manifest_sha256": manifest["manifest_sha256"],
               "units": len(sources), "test_metrics_opened": False}
    if seal_path.exists():
        payload.update({"status": "PREFLIGHT_PASS_EXISTING_EVALUATION_SEAL",
                        "evaluation_manifest_sha256": _validate_seal()["manifest_sha256"]})
    print(json.dumps(payload, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--preflight-only", action="store_true")
    actions.add_argument("--seal", action="store_true")
    actions.add_argument("--evaluate", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        preflight()
    elif args.seal:
        seal()
    else:
        evaluate(args.resume)


if __name__ == "__main__":
    main()
