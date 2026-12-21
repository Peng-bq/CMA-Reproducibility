"""Sealed fixed-grid evaluation for the CenterMamba gate decomposition.

Run ``--seal`` only after all three new training matrices are complete.  The
seal freezes checkpoint hashes and the already established fixed-mask and
realistic-degradation protocols before any new test inference is opened.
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
from typing import Any, Iterable

import numpy as np
import torch

import evaluate_jprs_fixed_mask_metrics as fixed
import evaluate_realistic_degradation_protocol as realistic
import run_gate_decomposition_ablation as training
from lambda_mamba.models.gate_decomposition_adapter import GateDecompositionAdapter
from run_conditional_missingness_adapter import load_legacy_checkpoint
from run_phase10_sensor_response import seed_everything


PROJECT_ROOT = training.PROJECT_ROOT
ROOT = training.ROOT / "evaluation"
MANIFEST = resolve_asset_path(ROOT / "gate_decomposition_evaluation_manifest.json")
PROTOCOL_VERSION = "cma_gate_decomposition_fixed_grid_eval_v1"
VARIANTS = training.VARIANTS
METRICS = fixed.METRIC_NAMES
BOOTSTRAP_SEED = 20260923
BOOTSTRAP_RESAMPLES = 10_000


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_new_json(path: Path, payload: Any) -> None:
    _write_new(path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _dependencies() -> dict[str, Path]:
    return {
        "evaluator": Path(__file__).resolve(),
        "training_runner": resolve_asset_path(training.__file__).resolve(),
        "gate_adapter": resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/models/gate_decomposition_adapter.py"),
        "fixed_grid_evaluator": resolve_asset_path(fixed.__file__).resolve(),
        "realistic_evaluator": resolve_asset_path(realistic.__file__).resolve(),
    }


def _validate_complete_training() -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    training_manifest = training._load_manifest()
    sources = training.original._center_sources()
    if len(sources) != 27:
        raise ValueError("Expected 27 frozen CenterMamba sources")
    records: dict[str, list[dict[str, Any]]] = {}
    for variant in VARIANTS:
        state = _read(training._state_path(variant))
        if state.get("protocol_semantic_sha256") != training_manifest["semantic_sha256"]:
            raise ValueError(f"Training state protocol mismatch: {variant}")
        if state.get("status") != "TRAINING_COMPLETE_TEST_NOT_OPENED" or state.get("test_metrics_used") is not False:
            raise ValueError(f"Training is not complete behind a no-test boundary: {variant}")
        if len(state.get("completed_units", [])) != 27:
            raise ValueError(f"Incomplete unit list: {variant}")
        items = []
        for source in sources:
            folder = training._unit_dir(variant, source)
            complete = _read(folder / "training_complete.json")
            checkpoint = training._checkpoint_path(variant, source)
            if complete.get("status") != "COMPLETE_GATE_DECOMPOSITION_TRAINING_NO_TEST_METRICS":
                raise ValueError(f"Invalid completion record: {folder}")
            if complete.get("test_metrics_used") is not False:
                raise ValueError(f"Test boundary crossed during training: {folder}")
            if complete.get("checkpoint_sha256") != _sha256(checkpoint):
                raise ValueError(f"Checkpoint hash mismatch: {checkpoint}")
            items.append(
                {
                    "unit": training._unit_id(source),
                    "path": str(checkpoint.relative_to(PROJECT_ROOT)),
                    "sha256": complete["checkpoint_sha256"],
                    "split_sha256": source["split_sha256"],
                }
            )
        records[variant] = items
    return training_manifest, sources, records


def seal() -> None:
    if MANIFEST.exists():
        payload = validate_manifest()
        print(json.dumps({"status": "ALREADY_SEALED", "semantic_sha256": payload["semantic_sha256"]}, indent=2))
        return
    training_manifest, sources, checkpoints = _validate_complete_training()
    fixed_manifest = resolve_asset_path(PROJECT_ROOT / training_manifest["evaluation_sources"]["fixed_mask_protocol"]["path"])
    realistic_manifest = resolve_asset_path(PROJECT_ROOT / training_manifest["evaluation_sources"]["realistic_protocol"]["path"])
    fixed_payload = _read(fixed_manifest)
    cma_summary = resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/fixed_mask_seed_evaluation_v1/scene_cluster_summary.csv")
    cma_audit = resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/fixed_mask_seed_evaluation_v1/clean_equivalence_audit.csv")
    if not cma_summary.is_file() or not cma_audit.is_file():
        raise FileNotFoundError("Frozen CMA fixed-grid summary is missing")
    payload = {
        "status": "SEALED_BEFORE_GATE_DECOMPOSITION_TEST_INFERENCE",
        "protocol_version": PROTOCOL_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_protocol_semantic_sha256": training_manifest["semantic_sha256"],
        "test_metrics_opened": False,
        "variants": list(VARIANTS),
        "gate_rules": {variant: training.GATE_RULES[variant] for variant in (*VARIANTS, "cma")},
        "checkpoint_inventory": checkpoints,
        "source_inventory": [training.original._center_source_manifest(source) for source in sources],
        "mask_seeds": list(fixed_payload["mask_seeds"]),
        "controlled_conditions": fixed_payload["controlled_conditions"],
        "realistic_protocol": {
            "path": str(realistic_manifest.relative_to(PROJECT_ROOT)),
            "file_sha256": _sha256(realistic_manifest),
            "semantic_sha256": "05e01ba29525f5f0d690a42123bfe4ca9ffa82604b988f92816ec028a3d364bc",
        },
        "reused_cma_evidence": {
            "summary_path": str(cma_summary.relative_to(PROJECT_ROOT)),
            "summary_sha256": _sha256(cma_summary),
            "clean_audit_path": str(cma_audit.relative_to(PROJECT_ROOT)),
            "clean_audit_sha256": _sha256(cma_audit),
        },
        "aggregation": {
            "controlled_masks": "same five fixed mask seeds shared across all model initializations",
            "fold": "average three model seeds and five mask seeds; folds descriptive because test centers overlap",
            "scene": "equal mean over three folds",
            "overall": "equal mean over three independent scenes",
            "interval": f"paired scene-cluster bootstrap with {BOOTSTRAP_RESAMPLES} resamples, seed {BOOTSTRAP_SEED}",
        },
        "code_sha256": {
            name: {"path": str(path.relative_to(PROJECT_ROOT)), "sha256": _sha256(path)}
            for name, path in _dependencies().items()
        },
    }
    payload["semantic_sha256"] = _canonical(payload)
    _write_new_json(MANIFEST, payload)
    _write_new(
        resolve_asset_path(ROOT / "gate_decomposition_evaluation_manifest.md"),
        "\n".join(
            [
                "# Gate-decomposition fixed-grid evaluation seal",
                "",
                f"- Protocol: `{PROTOCOL_VERSION}`",
                f"- Semantic SHA-256: `{payload['semantic_sha256']}`",
                f"- Frozen mask seeds: `{payload['mask_seeds']}`",
                "- All 81 new checkpoints were hashed before test inference.",
                "- The CMA row is reused from the already frozen fixed-grid evaluation.",
                "- No mask, condition, split, checkpoint, or aggregation rule may change after this seal.",
                "",
            ]
        ),
    )
    print(json.dumps({"status": "SEALED_READY_FOR_TEST_INFERENCE", "semantic_sha256": payload["semantic_sha256"], "checkpoints": 81}, indent=2))


def validate_manifest() -> dict[str, Any]:
    payload = _read(MANIFEST)
    semantic = payload.pop("semantic_sha256", None)
    if semantic != _canonical(payload):
        raise ValueError("Evaluation manifest semantic hash mismatch")
    payload["semantic_sha256"] = semantic
    if payload.get("status") != "SEALED_BEFORE_GATE_DECOMPOSITION_TEST_INFERENCE" or payload.get("test_metrics_opened") is not False:
        raise ValueError("Unexpected evaluation-manifest status")
    for item in payload["code_sha256"].values():
        path = resolve_asset_path(PROJECT_ROOT / item["path"])
        if _sha256(path) != item["sha256"]:
            raise ValueError(f"Evaluation code changed after seal: {path}")
    for items in payload["checkpoint_inventory"].values():
        for item in items:
            if _sha256(resolve_asset_path(PROJECT_ROOT / item["path"])) != item["sha256"]:
                raise ValueError(f"Checkpoint changed after seal: {item['path']}")
    protocol = resolve_asset_path(PROJECT_ROOT / payload["realistic_protocol"]["path"])
    if _sha256(protocol) != payload["realistic_protocol"]["file_sha256"]:
        raise ValueError("Realistic-degradation protocol changed after seal")
    loaded, _ = realistic.validate_protocol(protocol)
    if loaded.get("manifest_sha256") != payload["realistic_protocol"]["semantic_sha256"]:
        raise ValueError("Realistic-degradation semantic hash mismatch")
    reused = payload["reused_cma_evidence"]
    for prefix in ("summary", "clean_audit"):
        if _sha256(resolve_asset_path(PROJECT_ROOT / reused[f"{prefix}_path"])) != reused[f"{prefix}_sha256"]:
            raise ValueError(f"Frozen CMA {prefix} changed")
    return payload


def _load_model(variant: str, source: dict[str, Any], clean, device: torch.device) -> GateDecompositionAdapter:
    classes = int(source["data"]["num_classes"])
    bands = int(clean[0]["x"].shape[0])
    backbone, b0 = load_legacy_checkpoint(
        source["clean_checkpoint"],
        in_features=bands,
        hidden_dim=64,
        num_classes=classes,
        expected_split_sha256=source["split_sha256"],
        device=device,
    )
    if int(b0.get("step", -1)) != training.STEP:
        raise ValueError("Frozen B0 step mismatch")
    model = GateDecompositionAdapter(
        backbone,
        feature_dim=64,
        bottleneck_dim=16,
        include_wavelength=False,
        gate_variant=variant,
    ).to(device)
    payload = torch.load(training._checkpoint_path(variant, source), map_location="cpu")
    if payload.get("step") != training.STEP or payload.get("split_sha256") != source["split_sha256"]:
        raise ValueError("Gate-ablation checkpoint metadata mismatch")
    if payload.get("gate_variant") != variant or payload.get("include_wavelength") is not False:
        raise ValueError("Gate-ablation variant metadata mismatch")
    model.load_state_dict(payload["model"], strict=True)
    return model


def _record_pair(meta: dict[str, Any], variant: str, b0: dict[str, Any], adapted: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {**meta, "model": "b0", "metrics": b0},
        {**meta, "model": variant, "metrics": adapted},
    ]


def _evaluate_unit(variant: str, source: dict[str, Any], seeds: list[int], masks, device: torch.device) -> dict[str, Any]:
    zero, _, _ = fixed.final.center_primary.make_test_datasets(source)
    clean = zero["clean"]
    scene = str(source["key"]["scene"])
    fold = int(str(source["key"]["fold"]).rsplit("_", 1)[1])
    model_seed = int(source["key"]["initialization"])
    classes = int(source["data"]["num_classes"])
    seed_everything(model_seed)
    model = _load_model(variant, source, clean, device)
    base_meta = {"variant": variant, "scene": scene, "fold": fold, "model_seed": model_seed}
    records: list[dict[str, Any]] = []
    b0, adapted, audit = fixed._eval_pair(model, clean, device, classes, clean=True)
    if audit is None:
        raise RuntimeError("Clean audit was not produced")
    expect_exact = variant != "ungated"
    if bool(audit["exact_equivalence"]) != expect_exact:
        raise RuntimeError(f"Unexpected clean-equivalence outcome for {variant}: {scene}/fold-{fold}/{model_seed}")
    records.extend(_record_pair({**base_meta, "domain": "clean", "family": "clean", "condition": "clean", "mask_seed": None}, variant, b0, adapted))
    for condition, (kind, severity, family) in fixed.CONTROLLED.items():
        dataset = fixed.MultiSeedCorruptionDataset(clean, corruption=kind, severity=severity, seeds=seeds)
        results = fixed._eval_multiseed_pair(model, dataset, device, classes, seeds)
        for mask_seed in seeds:
            b0, adapted = results[mask_seed]
            records.extend(_record_pair({**base_meta, "domain": "controlled", "family": family, "condition": condition, "mask_seed": mask_seed}, variant, b0, adapted))
    for item in realistic.condition_records_for_source(source, masks):
        condition = str(item["degradation_condition"])
        dataset = realistic.FixedWavelengthMaskDataset(clean, item["masked_band_indices_0_based"], condition)
        b0, adapted, _ = fixed._eval_pair(model, dataset, device, classes, clean=False)
        records.extend(_record_pair({**base_meta, "domain": "realistic", "family": realistic.analysis_family(item), "condition": condition, "mask_seed": None, "actual_missing_ratio": float(item["actual_missing_ratio"])}, variant, b0, adapted))
    del model
    torch.cuda.empty_cache()
    return {"status": "COMPLETE", "unit": base_meta, "split_sha256": source["split_sha256"], "clean_audit": audit, "records": records}


def _unit_path(variant: str, source: dict[str, Any]) -> Path:
    key = source["key"]
    fold = int(str(key["fold"]).rsplit("_", 1)[1])
    return resolve_asset_path(ROOT / "units") / variant / str(key["scene"]) / f"fold_{fold}" / f"model_seed_{key['initialization']}.json"


def evaluate(variant: str, max_units: int | None) -> None:
    manifest = validate_manifest()
    seeds = list(manifest["mask_seeds"])
    _, masks = realistic.validate_protocol(resolve_asset_path(PROJECT_ROOT / manifest["realistic_protocol"]["path"]))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda")
    completed_now = 0
    sources = training.original._center_sources()
    for index, source in enumerate(sources, 1):
        path = _unit_path(variant, source)
        if path.exists():
            continue
        if max_units is not None and completed_now >= max_units:
            break
        print(json.dumps({"event": "test_unit_start", "variant": variant, "index": index, "total": 27, "unit": training._unit_id(source)}), flush=True)
        result = _evaluate_unit(variant, source, seeds, masks, device)
        _write_new_json(path, result)
        completed_now += 1
        print(json.dumps({"event": "test_unit_complete", "variant": variant, "index": index, "total": 27, "records": len(result["records"])}), flush=True)
    remaining = sum(not _unit_path(variant, source).exists() for source in sources)
    print(json.dumps({"status": "EVALUATION_YIELD", "variant": variant, "completed_now": completed_now, "remaining": remaining}, indent=2))


def _mean(values: Iterable[float]) -> float:
    return float(statistics.fmean(list(values)))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _bootstrap(values: list[float], offset: int) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED + offset)
    samples = array[rng.integers(0, len(array), size=(BOOTSTRAP_RESAMPLES, len(array)))].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high)


def _paired_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    index: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    names = ("variant", "scene", "fold", "model_seed", "mask_seed", "domain", "family", "condition")
    for record in records:
        key = tuple(record.get(name) for name in names)
        index.setdefault(key, {})[record["model"]] = record
    rows = []
    for key, pair in index.items():
        variant = str(key[0])
        if set(pair) != {"b0", variant}:
            raise ValueError(f"Unpaired record: {key}")
        row = {name: value for name, value in zip(names, key)}
        for metric in METRICS:
            row[f"b0_{metric}"] = float(pair["b0"]["metrics"][metric])
            row[f"variant_{metric}"] = float(pair[variant]["metrics"][metric])
            row[f"delta_{metric}"] = row[f"variant_{metric}"] - row[f"b0_{metric}"]
        rows.append(row)
    return rows


def _aggregate(pairs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    expanded = list(pairs)
    for variant in VARIANTS:
        for scene in sorted({row["scene"] for row in pairs if row["variant"] == variant}):
            for fold in sorted({row["fold"] for row in pairs if row["variant"] == variant and row["scene"] == scene}):
                subset = [row for row in pairs if row["variant"] == variant and row["scene"] == scene and row["fold"] == fold]
                for model_seed, mask_seed in sorted({(row["model_seed"], row["mask_seed"]) for row in subset if row["domain"] == "controlled"}):
                    identity = [row for row in subset if row["model_seed"] == model_seed and row["mask_seed"] == mask_seed]
                    for family in ("seen", "unseen_severity"):
                        items = [row for row in identity if row["family"] == family]
                        item = {"variant": variant, "scene": scene, "fold": fold, "model_seed": model_seed, "mask_seed": mask_seed, "domain": "controlled", "family": family, "condition": f"{family}_aggregate"}
                        for metric in METRICS:
                            for prefix in ("b0", "variant", "delta"):
                                item[f"{prefix}_{metric}"] = _mean(row[f"{prefix}_{metric}"] for row in items)
                        expanded.append(item)
                for model_seed in sorted({row["model_seed"] for row in subset if row["domain"] == "realistic"}):
                    real = [row for row in subset if row["domain"] == "realistic" and row["model_seed"] == model_seed]
                    family_items = []
                    for family in sorted({row["family"] for row in real}):
                        items = [row for row in real if row["family"] == family]
                        item = {"variant": variant, "scene": scene, "fold": fold, "model_seed": model_seed, "mask_seed": None, "domain": "realistic", "family": family, "condition": f"{family}_aggregate"}
                        for metric in METRICS:
                            for prefix in ("b0", "variant", "delta"):
                                item[f"{prefix}_{metric}"] = _mean(row[f"{prefix}_{metric}"] for row in items)
                        expanded.append(item)
                        family_items.append(item)
                    overall = {"variant": variant, "scene": scene, "fold": fold, "model_seed": model_seed, "mask_seed": None, "domain": "realistic", "family": "realistic_overall", "condition": "realistic_overall_aggregate"}
                    for metric in METRICS:
                        for prefix in ("b0", "variant", "delta"):
                            overall[f"{prefix}_{metric}"] = _mean(row[f"{prefix}_{metric}"] for row in family_items)
                    expanded.append(overall)
    aggregate_rows = [row for row in expanded if str(row["condition"]).endswith("_aggregate")]
    folds = []
    keys = sorted({(row["variant"], row["scene"], row["fold"], row["domain"], row["family"], row["condition"]) for row in aggregate_rows})
    for key in keys:
        items = [row for row in aggregate_rows if (row["variant"], row["scene"], row["fold"], row["domain"], row["family"], row["condition"]) == key]
        item = {name: value for name, value in zip(("variant", "scene", "fold", "domain", "family", "condition"), key)}
        item["paired_replicates"] = len(items)
        for metric in METRICS:
            for prefix in ("b0", "variant", "delta"):
                item[f"{prefix}_{metric}"] = _mean(row[f"{prefix}_{metric}"] for row in items)
        folds.append(item)
    scenes = []
    keys = sorted({(row["variant"], row["scene"], row["domain"], row["family"], row["condition"]) for row in folds})
    for key in keys:
        items = [row for row in folds if (row["variant"], row["scene"], row["domain"], row["family"], row["condition"]) == key]
        item = {name: value for name, value in zip(("variant", "scene", "domain", "family", "condition"), key)}
        item["folds"] = len(items)
        for metric in METRICS:
            for prefix in ("b0", "variant", "delta"):
                item[f"{prefix}_{metric}"] = _mean(row[f"{prefix}_{metric}"] for row in items)
        scenes.append(item)
    return aggregate_rows, folds, scenes


def aggregate() -> None:
    manifest = validate_manifest()
    units = []
    for variant in VARIANTS:
        paths = sorted((resolve_asset_path(ROOT / "units") / variant).glob("*/fold_*/model_seed_*.json"))
        if len(paths) != 27:
            raise RuntimeError(f"Incomplete evaluation matrix for {variant}: {len(paths)}/27")
        units.extend(_read(path) for path in paths)
    audits = [{"variant": unit["unit"]["variant"], "scene": unit["unit"]["scene"], "fold": unit["unit"]["fold"], "model_seed": unit["unit"]["model_seed"], **unit["clean_audit"]} for unit in units]
    expected = {"ungated": 0, "binary": 27, "q_only": 27}
    passes = {variant: sum(bool(item["exact_equivalence"]) for item in audits if item["variant"] == variant) for variant in VARIANTS}
    if passes != expected:
        raise RuntimeError(f"Unexpected clean-equivalence counts: {passes}")
    records = [record for unit in units for record in unit["records"]]
    scalar = [{**{key: value for key, value in record.items() if key != "metrics"}, **{key: record["metrics"][key] for key in (*METRICS, "loss", "samples")}} for record in records]
    pairs = _paired_rows(records)
    aggregate_pairs, folds, scenes = _aggregate(pairs)
    primary = [row for row in scenes if row["condition"] in {"seen_aggregate", "unseen_severity_aggregate", "realistic_overall_aggregate"}]
    summary = []
    for offset, key in enumerate(sorted({(row["variant"], row["domain"], row["family"], row["condition"]) for row in primary})):
        items = [row for row in primary if (row["variant"], row["domain"], row["family"], row["condition"]) == key]
        item = {name: value for name, value in zip(("variant", "domain", "family", "condition"), key)}
        item["independent_scenes"] = len(items)
        for metric in METRICS:
            values = [row[f"delta_{metric}"] for row in items]
            low, high = _bootstrap(values, offset * 19 + METRICS.index(metric))
            item[f"b0_{metric}"] = _mean(row[f"b0_{metric}"] for row in items)
            item[f"variant_{metric}"] = _mean(row[f"variant_{metric}"] for row in items)
            item[f"delta_{metric}"] = _mean(values)
            item[f"delta_{metric}_ci95_low"] = low
            item[f"delta_{metric}_ci95_high"] = high
            item[f"positive_scenes_{metric}"] = sum(value > 0 for value in values)
        matching = [row for row in folds if (row["variant"], row["domain"], row["family"], row["condition"]) == key]
        item["positive_folds_oa_descriptive"] = sum(row["delta_oa"] > 0 for row in matching)
        item["total_folds_descriptive"] = len(matching)
        item["clean_exact_passes"] = passes[item["variant"]]
        item["clean_exact_total"] = 27
        summary.append(item)
    _write_csv(resolve_asset_path(ROOT / "metrics_raw.csv"), scalar)
    _write_csv(resolve_asset_path(ROOT / "paired_metrics.csv"), pairs)
    _write_csv(resolve_asset_path(ROOT / "aggregate_pair_grid.csv"), aggregate_pairs)
    _write_csv(resolve_asset_path(ROOT / "fold_summary.csv"), folds)
    _write_csv(resolve_asset_path(ROOT / "scene_summary.csv"), scenes)
    _write_csv(resolve_asset_path(ROOT / "scene_cluster_summary.csv"), summary)
    _write_csv(resolve_asset_path(ROOT / "clean_equivalence_audit.csv"), audits)
    lines = [
        "# CenterMamba gate-decomposition ablation",
        "",
        "The three new variants use the same frozen sources, training schedule, data mixture, splits, and fixed test masks. Scene-cluster intervals resample the three scenes; fold counts are descriptive.",
        "",
        "| Gate | Family | Delta OA (pp) | Scene-cluster 95% interval (pp) | Positive scenes | Positive folds (descriptive) | Exact clean |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(f"| {training.GATE_RULES[row['variant']]} | {row['family']} | {100*row['delta_oa']:+.2f} | [{100*row['delta_oa_ci95_low']:+.2f}, {100*row['delta_oa_ci95_high']:+.2f}] | {row['positive_scenes_oa']}/{row['independent_scenes']} | {row['positive_folds_oa_descriptive']}/{row['total_folds_descriptive']} | {row['clean_exact_passes']}/27 |")
    lines.extend(["", "The frozen CMA row remains in the existing fixed-grid summary referenced and hashed by the evaluation manifest.", ""])
    _write_new(resolve_asset_path(ROOT / "summary.md"), "\n".join(lines))
    _write_new_json(resolve_asset_path(ROOT / "evaluation_complete.json"), {"status": "COMPLETE", "protocol_semantic_sha256": manifest["semantic_sha256"], "new_units": 81, "clean_exact_passes": passes, "created_utc": datetime.now(timezone.utc).isoformat()})
    print(json.dumps({"status": "COMPLETE", "new_units": 81, "clean_exact_passes": passes, "summary": str(resolve_asset_path(ROOT / "summary.md"))}, indent=2))


def preflight() -> None:
    manifest = validate_manifest()
    print(json.dumps({"status": "PREFLIGHT_PASS_TEST_NOT_OPENED", "protocol_semantic_sha256": manifest["semantic_sha256"], "variants": VARIANTS, "mask_seeds": manifest["mask_seeds"], "checkpoints": sum(len(items) for items in manifest["checkpoint_inventory"].values())}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--seal", action="store_true")
    actions.add_argument("--preflight", action="store_true")
    actions.add_argument("--evaluate", choices=VARIANTS)
    actions.add_argument("--aggregate", action="store_true")
    parser.add_argument("--max-units", type=int, default=None)
    args = parser.parse_args()
    if args.max_units is not None and args.max_units < 1:
        parser.error("--max-units must be positive")
    if args.seal:
        seal()
    elif args.preflight:
        preflight()
    elif args.evaluate:
        evaluate(args.evaluate, args.max_units)
    else:
        aggregate()


if __name__ == "__main__":
    main()
