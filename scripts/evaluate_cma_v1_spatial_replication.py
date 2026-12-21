"""Evaluate the frozen CMA-v1 independent spatial-replication matrix once.

This script separates a no-data preflight from the first test read. A started
run records immutable input hashes and may resume only against those inputs.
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

import torch

from lambda_mamba.data.corruptions import FixedGridSpectralCorruptionDataset
from lambda_mamba.data.deterministic_imputation import DeterministicImputationDataset
from lambda_mamba.data.splits import load_split
from lambda_mamba.models.conditional_missingness_adapter import ConditionalMissingnessAdapter
from run_conditional_missingness_adapter import (
    evaluate_adapter,
    evaluate_base,
    load_legacy_checkpoint,
    paired_deltas,
    summarized_metrics,
)
from run_phase10_sensor_response import (
    PROJECT_ROOT,
    EnviScene,
    HyperspectralPatchDataset,
    compute_band_statistics,
    load_yaml,
    seed_everything,
)


SCENES = {
    "hanchuan": ("whu_hi_hanchuan", "HanChuan"),
    "honghu": ("whu_hi_honghu", "HongHu"),
    "salinas": ("salinas_aviris", "Salinas"),
}
FOLDS = ("rep_fold_1", "rep_fold_2", "rep_fold_3")
INITIALIZATIONS = (20260911, 20260912, 20260913)
STEP = 4800
GROUPS = ("B0", "B1", "B2_CMA_v1", "B3_linear", "B4_nearest")
CORRUPTIONS = (
    ("random_drop_30", "random_drop", 0.30),
    ("contiguous_drop_20", "contiguous_drop", 0.20),
    ("random_drop_10", "random_drop", 0.10),
    ("random_drop_50", "random_drop", 0.50),
    ("contiguous_drop_10", "contiguous_drop", 0.10),
    ("contiguous_drop_30", "contiguous_drop", 0.30),
)
METRICS = (
    "clean_oa",
    "random30_oa",
    "contiguous20_oa",
    "seen_mean_oa",
    "unseen_mean_oa",
    "clean_aa",
    "clean_macro_f1",
    "clean_kappa",
)
COMPARISONS = {
    "CMA_minus_B0": ("B2_CMA_v1", "B0"),
    "CMA_minus_B1": ("B2_CMA_v1", "B1"),
    "CMA_minus_linear": ("B2_CMA_v1", "B3_linear"),
    "CMA_minus_nearest": ("B2_CMA_v1", "B4_nearest"),
}


def canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def require_under_project(path: Path) -> Path:
    resolved = path.resolve()
    if PROJECT_ROOT not in (resolved, *resolved.parents):
        raise ValueError(f"Path is outside the project root: {resolved}")
    return resolved


def verify_preregistration() -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_path = resolve_asset_path(PROJECT_ROOT / "runs/spatial_replication/preflight/replication_split_manifest.json")
    prereg_path = resolve_asset_path(PROJECT_ROOT / "reports/spatial_replication/cma_v1_spatial_replication_preregistration.json")
    manifest = read_json(manifest_path)
    prereg = read_json(prereg_path)
    claimed_manifest = manifest.pop("manifest_sha256", None)
    if claimed_manifest != canonical_sha256(manifest):
        raise ValueError("Replication split manifest semantic checksum mismatch")
    manifest["manifest_sha256"] = claimed_manifest
    claimed_prereg = prereg.pop("preregistration_sha256", None)
    if claimed_prereg != canonical_sha256(prereg):
        raise ValueError("Preregistration semantic checksum mismatch")
    prereg["preregistration_sha256"] = claimed_prereg

    expected_matrix = {
        "B0": "Clean-only full Legacy CenterMamba",
        "B1": "Full-model 85:15 mixed Legacy CenterMamba",
        "B2": "CMA-v1 from fold/init-matched frozen B0",
        "B3": "Deterministic raw-reflectance linear imputation plus frozen B0",
        "B4": "Deterministic nearest-band imputation plus frozen B0",
    }
    if prereg.get("status") != "preregistered_pretraining":
        raise ValueError("Preregistration is not in frozen pretraining state")
    if prereg.get("test_metrics_used_before_preregistration") is not False:
        raise ValueError("Preregistration records previous test use")
    if prereg.get("split_manifest", {}).get("manifest_sha256") != claimed_manifest:
        raise ValueError("Preregistration does not match this split manifest")
    if prereg.get("unit_count", {}).get("paired_training_units") != 27:
        raise ValueError("Preregistration does not require 27 paired units")
    if prereg.get("frozen_matrix") != expected_matrix:
        raise ValueError("Frozen B0--B4 matrix mismatch")
    return manifest, prereg


def expected_fold(manifest: dict[str, Any], scene: str, fold: str) -> dict[str, Any]:
    matches = [item for item in manifest["scenes"][scene]["folds"] if item["fold_id"] == fold]
    if len(matches) != 1:
        raise ValueError(f"No unique split manifest entry for {scene}/{fold}")
    return matches[0]


def screen_path_for(report_dir: Path) -> Path:
    matches = sorted(report_dir.glob("*screen*.json"))
    if len(matches) != 1:
        raise ValueError(f"Expected one screen JSON in {report_dir}; found {len(matches)}")
    return matches[0]


def assert_clean_equivalence(equivalence: dict[str, Any], source: Path) -> None:
    if equivalence.get("status") != "PASS":
        raise ValueError(f"Clean equivalence did not pass: {source}")
    if int(equivalence.get("samples", 0)) < 32:
        raise ValueError(f"Insufficient clean-equivalence samples: {source}")
    if float(equivalence.get("max_abs_diff", float("inf"))) > 1e-5:
        raise ValueError(f"Clean equivalence logit bound failed: {source}")
    if float(equivalence.get("gate_max", float("inf"))) != 0.0:
        raise ValueError(f"Clean gate was not exactly zero: {source}")
    if float(equivalence.get("adapter_output_norm_max", float("inf"))) != 0.0:
        raise ValueError(f"Clean adapter output was not exactly zero: {source}")


def prepare_source(scene: str, fold: str, initialization: int, manifest: dict[str, Any]) -> dict[str, Any]:
    dataset, scene_id = SCENES[scene]
    report_dir = resolve_asset_path(PROJECT_ROOT / "reports/spatial_replication/training") / scene / fold / f"init_{initialization}"
    screen_path = screen_path_for(report_dir)
    screen = read_json(screen_path)
    if screen.get("status") != "completed" or int(screen.get("step", -1)) != STEP:
        raise ValueError(f"Incomplete training source: {screen_path}")
    if screen.get("test_metrics_used") is not False:
        raise ValueError(f"Training source already used test data: {screen_path}")
    if screen.get("dataset") != dataset or screen.get("scene_id") != scene_id:
        raise ValueError(f"Scene mismatch: {screen_path}")
    if int(screen.get("seed", -1)) != initialization:
        raise ValueError(f"Initialization mismatch: {screen_path}")
    assert_clean_equivalence(screen.get("clean_equivalence", {}), screen_path)

    output = require_under_project(resolve_asset_path(screen["output"]))
    run_config_path = output / "config.json"
    run_config = read_json(run_config_path)
    if run_config.get("test_metrics_used") is not False:
        raise ValueError(f"Run config records test use: {run_config_path}")
    if int(run_config.get("seed", -1)) != initialization:
        raise ValueError(f"Run-config initialization mismatch: {run_config_path}")
    if int(run_config.get("clean_checkpoint_step", -1)) != STEP or int(run_config.get("mixed_checkpoint_step", -1)) != STEP:
        raise ValueError(f"Non-frozen checkpoint selection: {run_config_path}")
    if run_config.get("descriptor_mode") != "mask_wavelength" or int(run_config.get("bottleneck_dim", -1)) != 16:
        raise ValueError(f"CMA-v1 definition mismatch: {run_config_path}")

    config_path = require_under_project(resolve_asset_path(run_config["source"]))
    config = load_yaml(config_path)
    data_path = require_under_project(resolve_asset_path(PROJECT_ROOT / config["dataset_config"]))
    data = load_yaml(data_path)
    if data.get("name") != dataset or data.get("scene_id") != scene_id:
        raise ValueError(f"Dataset config mismatch: {data_path}")

    split_path = require_under_project(resolve_asset_path(run_config["split_file"]))
    expected = expected_fold(manifest, scene, fold)
    split, split_meta = load_split(split_path, expected_digest=str(expected["split_sha256"]))
    if split_meta.get("dataset") != dataset or split_meta.get("scene_key") != scene:
        raise ValueError(f"Split scene mismatch: {split_path}")
    expected_fold_seed = int(expected.get("fold_seed", expected.get("seed", -1)))
    if split_meta.get("fold_id") != fold or int(split_meta.get("fold_seed", -1)) != expected_fold_seed:
        raise ValueError(f"Split fold mismatch: {split_path}")
    if len(split["test"]) != int(manifest["split_counts"]["test_per_class"]) * int(data["num_classes"]):
        raise ValueError(f"Unexpected test count: {split_path}")
    if screen["clean_equivalence"].get("split_sha256") != split_meta["sha256"]:
        raise ValueError(f"CMA and split digest mismatch: {screen_path}")

    clean_checkpoint = require_under_project(resolve_asset_path(run_config["clean_checkpoint"]))
    mixed_checkpoint = require_under_project(resolve_asset_path(run_config["mixed_checkpoint"]))
    adapter_checkpoint = output / f"conditional_adapter_mask_wavelength_{STEP}.pt"
    paths = (
        screen_path, run_config_path, config_path, data_path, split_path,
        clean_checkpoint, mixed_checkpoint, adapter_checkpoint,
    )
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return {
        "key": {
            "scene": scene,
            "dataset": dataset,
            "scene_id": scene_id,
            "fold": fold,
            "fold_seed": expected_fold_seed,
            "initialization": initialization,
        },
        "screen_path": screen_path,
        "screen": screen,
        "run_config_path": run_config_path,
        "run_config": run_config,
        "config_path": config_path,
        "data_path": data_path,
        "data": data,
        "split_path": split_path,
        "split": split,
        "split_sha256": str(split_meta["sha256"]),
        "clean_checkpoint": clean_checkpoint,
        "mixed_checkpoint": mixed_checkpoint,
        "adapter_checkpoint": adapter_checkpoint,
    }


def collect_sources(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    sources = [
        prepare_source(scene, fold, initialization, manifest)
        for scene in SCENES
        for fold in FOLDS
        for initialization in INITIALIZATIONS
    ]
    expected = {(scene, fold, initialization) for scene in SCENES for fold in FOLDS for initialization in INITIALIZATIONS}
    keys = {(s["key"]["scene"], s["key"]["fold"], s["key"]["initialization"]) for s in sources}
    if len(sources) != 27 or keys != expected:
        raise ValueError("Source matrix is incomplete or duplicated")
    return sources


def source_manifest(source: dict[str, Any]) -> dict[str, Any]:
    paths = {
        name: source[name]
        for name in (
            "screen_path", "run_config_path", "config_path", "data_path", "split_path",
            "clean_checkpoint", "mixed_checkpoint", "adapter_checkpoint",
        )
    }
    return {
        **source["key"],
        "split_sha256": source["split_sha256"],
        "files": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in paths.items()
        },
    }


def make_test_datasets(source: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    config = load_yaml(source["config_path"])
    required = {name: (kind, severity) for name, kind, severity in CORRUPTIONS}
    observed = {
        str(spec["name"]): (str(spec["type"]), float(spec["severity"]))
        for spec in config["evaluation"]["corruptions"]
    }
    if observed != required:
        raise ValueError(f"Evaluation corruption protocol mismatch: {source['config_path']}")
    data = source["data"]
    root = resolve_asset_path(PROJECT_ROOT / data["directory"])
    scene = EnviScene.open(
        root / data["cube_header"], root / data["cube_file"],
        root / data["label_header"], root / data["label_file"],
        scene_id=data["scene_id"], sensor_id=data["sensor_id"],
    )
    mean, std = compute_band_statistics(scene.cube, source["split"]["train"])
    clean = HyperspectralPatchDataset(
        scene, source["split"]["test"], patch_size=int(config["patch_size"]),
        band_mean=mean, band_std=std,
        split_id=f"sealed-replication:{source['key']['fold_seed']}:test",
    )
    zero_fill: dict[str, Any] = {"clean": clean}
    linear: dict[str, Any] = {"clean": clean}
    nearest: dict[str, Any] = {"clean": clean}
    canonical = clean[0]["wavelength_nm"]
    for name, kind, severity in CORRUPTIONS:
        zero_fill[name] = FixedGridSpectralCorruptionDataset(
            clean, corruption=kind, severity=severity, seed=source["key"]["fold_seed"],
        )
        common = {
            "canonical_wavelength_nm": canonical,
            "band_mean": torch.as_tensor(mean),
            "band_std": torch.as_tensor(std),
            "corruption": kind,
            "severity": severity,
            "seed": source["key"]["fold_seed"],
        }
        linear[name] = DeterministicImputationDataset(clean, mode="linear", **common)
        nearest[name] = DeterministicImputationDataset(clean, mode="nearest", **common)
    return zero_fill, linear, nearest


def evaluate_group(
    group: str,
    model: torch.nn.Module,
    evaluator,
    datasets: dict[str, Any],
    source: dict[str, Any],
    partial: dict[str, Any],
    device: torch.device,
    persist,
) -> None:
    results = partial.setdefault(group, {})
    config = load_yaml(source["config_path"])
    classes = int(source["data"]["num_classes"])
    for condition, dataset in datasets.items():
        if condition in results:
            continue
        print(json.dumps({"event": "evaluate", "group": group, "condition": condition, **source["key"]}), flush=True)
        results[condition] = evaluator(
            model, dataset, config, device, classes, source["key"]["initialization"]
        )
        persist()
        print(json.dumps({"event": "condition_complete", "group": group, "condition": condition, "oa": results[condition]["oa"], **source["key"]}), flush=True)


def source_id(source: dict[str, Any]) -> str:
    key = source["key"]
    return f"{key['scene']}__{key['fold']}__init_{key['initialization']}"


def complete_record(source: dict[str, Any], partial: dict[str, Any]) -> dict[str, Any]:
    required_conditions = {"clean", *(name for name, _, _ in CORRUPTIONS)}
    if set(partial) != set(GROUPS) or any(set(partial[group]) != required_conditions for group in GROUPS):
        raise RuntimeError(f"Source is incomplete: {source_id(source)}")
    summary = {group: summarized_metrics(partial[group]) for group in GROUPS}
    return {
        "status": "completed",
        **source["key"],
        "step": STEP,
        "split_sha256": source["split_sha256"],
        "test_samples": len(source["split"]["test"]),
        "test_metrics_used": True,
        "source_screen": str(source["screen_path"]),
        "summary": summary,
        "evaluations": partial,
        "deltas": {
            name: paired_deltas(summary[left], summary[right])
            for name, (left, right) in COMPARISONS.items()
        },
    }


def evaluate_source(source: dict[str, Any], partial: dict[str, Any], device: torch.device, persist) -> dict[str, Any]:
    zero_fill, linear, nearest = make_test_datasets(source)
    classes = int(source["data"]["num_classes"])
    in_features = zero_fill["clean"][0]["x"].shape[0]
    seed_everything(source["key"]["initialization"])

    b0, b0_payload = load_legacy_checkpoint(
        source["clean_checkpoint"], in_features=in_features, hidden_dim=64,
        num_classes=classes, expected_split_sha256=source["split_sha256"], device=device,
    )
    if int(b0_payload.get("step", -1)) != STEP:
        raise ValueError(f"B0 checkpoint step mismatch: {source['clean_checkpoint']}")
    evaluate_group("B0", b0, evaluate_base, zero_fill, source, partial, device, persist)
    evaluate_group("B3_linear", b0, evaluate_base, linear, source, partial, device, persist)
    evaluate_group("B4_nearest", b0, evaluate_base, nearest, source, partial, device, persist)
    del b0
    torch.cuda.empty_cache()

    b1, b1_payload = load_legacy_checkpoint(
        source["mixed_checkpoint"], in_features=in_features, hidden_dim=64,
        num_classes=classes, expected_split_sha256=source["split_sha256"], device=device,
    )
    if int(b1_payload.get("step", -1)) != STEP:
        raise ValueError(f"B1 checkpoint step mismatch: {source['mixed_checkpoint']}")
    evaluate_group("B1", b1, evaluate_base, zero_fill, source, partial, device, persist)
    del b1
    torch.cuda.empty_cache()

    backbone, _ = load_legacy_checkpoint(
        source["clean_checkpoint"], in_features=in_features, hidden_dim=64,
        num_classes=classes, expected_split_sha256=source["split_sha256"], device=device,
    )
    cma = ConditionalMissingnessAdapter(
        backbone, feature_dim=64, bottleneck_dim=16, include_wavelength=True,
    ).to(device)
    payload = torch.load(source["adapter_checkpoint"], map_location="cpu")
    if payload.get("split_sha256") != source["split_sha256"] or int(payload.get("step", -1)) != STEP:
        raise ValueError(f"CMA checkpoint mismatch: {source['adapter_checkpoint']}")
    cma.load_state_dict(payload["model"], strict=True)
    evaluate_group("B2_CMA_v1", cma, evaluate_adapter, zero_fill, source, partial, device, persist)
    del cma
    torch.cuda.empty_cache()
    return complete_record(source, partial)


def stats(values: list[float]) -> dict[str, float]:
    return {
        "mean": float(statistics.mean(values)),
        "sample_std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def aggregate(records: list[dict[str, Any]], input_manifest: dict[str, Any]) -> dict[str, Any]:
    if len(records) != 27:
        raise ValueError(f"Expected 27 completed records, found {len(records)}")
    scenes: dict[str, Any] = {}
    scene_seen, scene_unseen, scene_contiguous, fold_seen = [], [], [], []
    for scene, (_, scene_id) in SCENES.items():
        items = [record for record in records if record["scene"] == scene]
        if len(items) != 9:
            raise ValueError(f"Expected 9 records for {scene}, found {len(items)}")
        groups = {
            group: {metric: stats([r["summary"][group][metric] for r in items]) for metric in METRICS}
            for group in GROUPS
        }
        deltas = {
            name: {
                metric: stats([r["deltas"][name][f"delta_{metric}"] for r in items])
                for metric in METRICS
            }
            for name in COMPARISONS
        }
        fold_rows = []
        for fold in FOLDS:
            fold_items = [r for r in items if r["fold"] == fold]
            if len(fold_items) != 3:
                raise ValueError(f"Expected three initializations for {scene}/{fold}")
            gain = float(statistics.mean(r["deltas"]["CMA_minus_B0"]["delta_seen_mean_oa"] for r in fold_items))
            fold_seen.append(gain)
            fold_rows.append({"fold": fold, "CMA_minus_B0_seen_gain": gain})
        scene_seen.append(deltas["CMA_minus_B0"]["seen_mean_oa"]["mean"])
        scene_unseen.append(deltas["CMA_minus_B0"]["unseen_mean_oa"]["mean"])
        scene_contiguous.append(deltas["CMA_minus_B0"]["contiguous20_oa"]["mean"])
        scenes[scene] = {
            "scene_id": scene_id, "units": 9, "groups": groups,
            "paired_deltas": deltas, "fold_seen_gains": fold_rows,
        }
    all_deltas = {
        name: {
            metric: stats([r["deltas"][name][f"delta_{metric}"] for r in records])
            for metric in METRICS
        }
        for name in COMPARISONS
    }
    criteria = {
        "clean_equivalence_27_of_27": True,
        "all_scene_seen_positive": all(value > 0 for value in scene_seen),
        "positive_fold_seen_units": sum(value > 0 for value in fold_seen),
        "overall_unweighted_scene_mean_unseen_gain": float(statistics.mean(scene_unseen)),
        "scenes_nonnegative_contiguous20": sum(value >= 0 for value in scene_contiguous),
        "overall_unweighted_scene_mean_seen_gain": float(statistics.mean(scene_seen)),
    }
    criteria["strong_replication_pass"] = bool(
        criteria["all_scene_seen_positive"]
        and criteria["positive_fold_seen_units"] == 9
        and criteria["overall_unweighted_scene_mean_unseen_gain"] >= 0
        and criteria["scenes_nonnegative_contiguous20"] >= 2
    )
    criteria["replication_pass"] = bool(
        criteria["all_scene_seen_positive"]
        and criteria["positive_fold_seen_units"] >= 7
        and criteria["overall_unweighted_scene_mean_unseen_gain"] >= 0
    )
    if criteria["overall_unweighted_scene_mean_seen_gain"] <= 0 or sum(value <= 0 for value in scene_seen) >= 2:
        decision = "FAIL"
    elif criteria["strong_replication_pass"]:
        decision = "STRONG PASS"
    elif criteria["replication_pass"]:
        decision = "PASS"
    else:
        decision = "HOLD"
    return {
        "status": "completed",
        "protocol": "cma_v1_independent_spatial_replication_one_time_sealed_test",
        "decision": decision,
        "test_metrics_used": True,
        "records": 27,
        "groups": list(GROUPS),
        "input_manifest_sha256": sha256_file(resolve_asset_path(input_manifest["path"])),
        "criteria": criteria,
        "scenes": scenes,
        "overall_paired_deltas": all_deltas,
        "records_detail": records,
    }


def write_csv(path: Path, report: dict[str, Any]) -> None:
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scene", "fold", "initialization", "comparison", "metric", "delta"])
        for record in report["records_detail"]:
            for comparison, deltas in record["deltas"].items():
                for metric in METRICS:
                    writer.writerow([
                        record["scene"], record["fold"], record["initialization"],
                        comparison, metric, deltas[f"delta_{metric}"],
                    ])


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    rows = []
    for item in report["scenes"].values():
        delta = item["paired_deltas"]["CMA_minus_B0"]
        rows.append(
            f"| {item['scene_id']} | {100 * delta['clean_oa']['mean']:.2f} +/- {100 * delta['clean_oa']['sample_std']:.2f} | "
            f"{100 * delta['seen_mean_oa']['mean']:.2f} +/- {100 * delta['seen_mean_oa']['sample_std']:.2f} | "
            f"{100 * delta['unseen_mean_oa']['mean']:.2f} +/- {100 * delta['unseen_mean_oa']['sample_std']:.2f} | "
            f"{100 * delta['contiguous20_oa']['mean']:.2f} +/- {100 * delta['contiguous20_oa']['sample_std']:.2f} |"
        )
    c = report["criteria"]
    path.write_text(
        f"""# CMA-v1 Independent Spatial Replication — Sealed Results

**Decision: {report['decision']}**

| Scene | CMA-B0 Delta Clean OA (pp) | Delta Seen OA (pp) | Delta Unseen OA (pp) | Delta Contiguous-20 OA (pp) |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

- Positive scene-fold Seen gains: {c['positive_fold_seen_units']}/9
- Overall unweighted scene mean Seen gain: {100 * c['overall_unweighted_scene_mean_seen_gain']:.2f} pp
- Overall unweighted scene mean Unseen gain: {100 * c['overall_unweighted_scene_mean_unseen_gain']:.2f} pp
- Scenes with nonnegative Contiguous-20 gain: {c['scenes_nonnegative_contiguous20']}/3
- Strong replication PASS: {c['strong_replication_pass']}
- Replication PASS: {c['replication_pass']}

All 27 sources were evaluated only against the immutable input manifest.
""",
        encoding="utf-8",
    )


def write_decision(path: Path, report: dict[str, Any]) -> None:
    c = report["criteria"]
    path.write_text(
        f"""# CMA-v1 Independent Spatial Replication Decision

**{report['decision']}**

| Criterion | Result |
|---|---:|
| 27/27 exact clean-equivalence passes | {c['clean_equivalence_27_of_27']} |
| All three scene Seen gains positive | {c['all_scene_seen_positive']} |
| Positive fold Seen gains | {c['positive_fold_seen_units']}/9 |
| Overall scene-mean Unseen gain nonnegative | {c['overall_unweighted_scene_mean_unseen_gain'] >= 0} |
| Scenes with nonnegative Contiguous-20 gain | {c['scenes_nonnegative_contiguous20']}/3 |
| Strong replication PASS | {c['strong_replication_pass']} |
| Replication PASS | {c['replication_pass']} |

The decision uses the frozen PASS/HOLD/FAIL protocol and does not authorize post-test method changes.
""",
        encoding="utf-8",
    )


def initial_state(input_manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "protocol": "controlled_resume_same_immutable_cma_v1_replication_manifest_only",
        "input_manifest_sha256": sha256_file(resolve_asset_path(input_manifest["path"])),
        "test_metrics_used": True,
        "partial_evaluations": {},
        "completed_records": [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    manifest, prereg = verify_preregistration()
    sources = collect_sources(manifest)
    input_payload = {
        "protocol": "cma_v1_independent_spatial_replication_one_time_sealed_test",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "test_metrics_used": False,
        "split_manifest_semantic_sha256": manifest["manifest_sha256"],
        "preregistration_semantic_sha256": prereg["preregistration_sha256"],
        "sources": [source_manifest(source) for source in sources],
    }
    if args.preflight_only:
        print(json.dumps({
            "status": "PASS", "sources": len(sources), "test_metrics_used": False,
            "split_manifest_semantic_sha256": manifest["manifest_sha256"],
            "preregistration_semantic_sha256": prereg["preregistration_sha256"],
        }, indent=2))
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Sealed replication evaluation requires CUDA")

    run_dir = args.run_dir.resolve()
    input_path = run_dir / "sealed_input_manifest.json"
    state_path = run_dir / "resume_state.json"
    if args.resume:
        if not input_path.is_file() or not state_path.is_file():
            raise FileNotFoundError("Resume requires its immutable manifest and state")
        frozen = read_json(input_path)
        if frozen.get("sources") != input_payload["sources"]:
            raise ValueError("Source paths or hashes changed; resume is forbidden")
        if frozen.get("split_manifest_semantic_sha256") != input_payload["split_manifest_semantic_sha256"]:
            raise ValueError("Split manifest changed; resume is forbidden")
        if frozen.get("preregistration_semantic_sha256") != input_payload["preregistration_semantic_sha256"]:
            raise ValueError("Preregistration changed; resume is forbidden")
        state = read_json(state_path)
        if state.get("input_manifest_sha256") != sha256_file(input_path):
            raise ValueError("Resume state belongs to a different input manifest")
    else:
        if run_dir.exists():
            raise FileExistsError(f"Refusing to reuse an evaluation directory: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=False)
        input_payload["path"] = str(input_path)
        write_json(input_path, input_payload)
        state = initial_state(input_payload)
        write_json(state_path, state)

    completed = {source_id({"key": record}): record for record in state["completed_records"]}
    device = torch.device("cuda")
    for index, source in enumerate(sources, start=1):
        identifier = source_id(source)
        if identifier in completed:
            continue
        partial = state["partial_evaluations"].setdefault(identifier, {})

        def persist() -> None:
            write_json(state_path, state)

        print(json.dumps({"event": "source_start", "index": index, "total": 27, **source["key"]}), flush=True)
        record = evaluate_source(source, partial, device, persist)
        state["completed_records"].append(record)
        state["partial_evaluations"].pop(identifier, None)
        write_json(state_path, state)

    if len(state["completed_records"]) != 27:
        raise RuntimeError("Evaluation stopped before all 27 sources completed")
    report = aggregate(state["completed_records"], read_json(input_path))
    reports = resolve_asset_path(PROJECT_ROOT / "reports/spatial_replication")
    targets = (
        reports / "cma_v1_spatial_replication_results.json",
        reports / "cma_v1_spatial_replication_results.md",
        reports / "cma_v1_spatial_replication_results.csv",
        reports / "cma_v1_spatial_replication_decision.md",
    )
    if any(path.exists() for path in targets):
        raise FileExistsError("Formal result output already exists; refusing to overwrite")
    write_json(targets[0], report)
    write_markdown(targets[1], report)
    write_csv(targets[2], report)
    write_decision(targets[3], report)
    write_json(run_dir / "evaluation_complete.json", {
        "status": "completed", "records": 27, "decision": report["decision"], "test_metrics_used": True,
    })
    print(json.dumps({"status": "completed", "decision": report["decision"], "run_dir": str(run_dir)}), flush=True)


if __name__ == "__main__":
    main()
