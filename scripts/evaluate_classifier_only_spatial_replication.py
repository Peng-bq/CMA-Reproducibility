"""One controlled sealed evaluation of the preregistered classifier-only baseline."""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lambda_mamba.data.corruptions import FixedGridSpectralCorruptionDataset
from lambda_mamba.data.splits import load_split
from run_conditional_missingness_adapter import evaluate_base, load_legacy_checkpoint, summarized_metrics
from run_phase10_sensor_response import PROJECT_ROOT, EnviScene, HyperspectralPatchDataset, compute_band_statistics, load_yaml, seed_everything

SCENES = {"hanchuan": ("whu_hi_hanchuan", "HanChuan"), "honghu": ("whu_hi_honghu", "HongHu"), "salinas": ("salinas_aviris", "Salinas")}
FOLDS = ("rep_fold_1", "rep_fold_2", "rep_fold_3")
INITS = (20260911, 20260912, 20260913)
CONDITIONS = (("random_drop_30", "random_drop", .30), ("contiguous_drop_20", "contiguous_drop", .20), ("random_drop_10", "random_drop", .10), ("random_drop_50", "random_drop", .50), ("contiguous_drop_10", "contiguous_drop", .10), ("contiguous_drop_30", "contiguous_drop", .30))


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: Any) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def key(scene: str, fold: str, init: int) -> str:
    return f"{scene}__{fold}__init_{init}"


def sources() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base = read(resolve_asset_path(PROJECT_ROOT / "reports/spatial_replication/cma_v1_spatial_replication_results.json"))
    if base.get("records") != 27 or base.get("decision") != "STRONG PASS":
        raise ValueError("Frozen CMA replication source is incomplete")
    original = {key(r["scene"], r["fold"], int(r["initialization"])): r for r in base["records_detail"]}
    result = []
    for scene, (dataset, scene_id) in SCENES.items():
        for fold in FOLDS:
            for init in INITS:
                report_path = resolve_asset_path(PROJECT_ROOT / "reports/final_baselines/classifier_only_training") / scene / fold / f"init_{init}" / "classifier_only_training_report.json"
                report = read(report_path)
                if report.get("status") != "completed" or report.get("test_metrics_used") is not False or report.get("step") != 4800:
                    raise ValueError(f"Invalid classifier training report: {report_path}")
                if report.get("dataset") != dataset or report.get("scene_id") != scene_id or int(report.get("seed", -1)) != init:
                    raise ValueError(f"Classifier identity mismatch: {report_path}")
                original_record = original[key(scene, fold, init)]
                if report.get("split_sha256") != original_record["split_sha256"]:
                    raise ValueError(f"Split mismatch: {report_path}")
                output = resolve_asset_path(report["output"]).resolve()
                checkpoint = output / "classifier_only_4800.pt"
                config = read(output / "config.json")
                if config.get("test_metrics_used") is not False:
                    raise ValueError(f"Classifier config records test use: {output}")
                for path in (report_path, checkpoint, output / "config.json"):
                    if not path.is_file():
                        raise FileNotFoundError(path)
                result.append({"scene": scene, "fold": fold, "init": init, "dataset": dataset, "scene_id": scene_id, "report": report, "report_path": report_path, "checkpoint": checkpoint, "config": config, "original": original_record})
    if len(result) != 27:
        raise ValueError("Classifier matrix incomplete")
    return result, base


def manifest(source: dict[str, Any]) -> dict[str, Any]:
    return {"scene": source["scene"], "fold": source["fold"], "init": source["init"], "split_sha256": source["report"]["split_sha256"], "files": {n: {"path": str(p), "sha256": sha(p)} for n, p in (("report", source["report_path"]), ("checkpoint", source["checkpoint"]), ("config", resolve_asset_path(source["report"]["output"]) / "config.json"))}}


def datasets(source: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], int, dict[str, Any]]:
    config_path = resolve_asset_path(source["config"]["source"])
    config = load_yaml(config_path)
    data = load_yaml(resolve_asset_path(PROJECT_ROOT / config["dataset_config"]))
    split, meta = load_split(resolve_asset_path(source["report"]["split_file"]), expected_digest=source["report"]["split_sha256"])
    if meta.get("fold_id") != source["fold"]:
        raise ValueError("Fold mismatch")
    root = resolve_asset_path(PROJECT_ROOT / data["directory"])
    scene = EnviScene.open(root / data["cube_header"], root / data["cube_file"], root / data["label_header"], root / data["label_file"], scene_id=data["scene_id"], sensor_id=data["sensor_id"])
    mean, std = compute_band_statistics(scene.cube, split["train"])
    test = HyperspectralPatchDataset(scene, split["test"], patch_size=int(config["patch_size"]), band_mean=mean, band_std=std, split_id=f"sealed-replication:{meta['fold_seed']}:test")
    out: dict[str, Any] = {"clean": test}
    for name, kind, severity in CONDITIONS:
        out[name] = FixedGridSpectralCorruptionDataset(test, corruption=kind, severity=severity, seed=int(meta["fold_seed"]))
    return out, data, scene.cube.shape[-1], config


def run_source(source: dict[str, Any], partial: dict[str, Any], state_path: Path) -> dict[str, Any]:
    sets, data, bands, config = datasets(source)
    seed_everything(source["init"])
    model, payload = load_legacy_checkpoint(source["checkpoint"], in_features=bands, hidden_dim=64, num_classes=int(data["num_classes"]), expected_split_sha256=source["report"]["split_sha256"], device=torch.device("cuda"))
    if payload.get("method") != "classifier_only_from_frozen_B0" or int(payload.get("step", -1)) != 4800:
        raise ValueError("Classifier checkpoint mismatch")
    for condition, dataset in sets.items():
        if condition in partial:
            continue
        print(json.dumps({"event": "evaluate", "condition": condition, "scene": source["scene"], "fold": source["fold"], "init": source["init"]}), flush=True)
        partial[condition] = evaluate_base(model, dataset, config, torch.device("cuda"), int(data["num_classes"]), source["init"])
        write(state_path, STATE)
    if set(partial) != {"clean", *(x[0] for x in CONDITIONS)}:
        raise RuntimeError("Incomplete conditions")
    summary = summarized_metrics(partial)
    b0 = source["original"]["summary"]["B0"]
    cma = source["original"]["summary"]["B2_CMA_v1"]
    return {"scene": source["scene"], "fold": source["fold"], "initialization": source["init"], "dataset": source["dataset"], "scene_id": source["scene_id"], "split_sha256": source["report"]["split_sha256"], "test_metrics_used": True, "summary": summary, "evaluations": partial, "delta_vs_b0": {m: summary[m]-b0[m] for m in ("clean_oa","seen_mean_oa","unseen_mean_oa")}, "delta_vs_cma": {m: summary[m]-cma[m] for m in ("clean_oa","seen_mean_oa","unseen_mean_oa")}}


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    scenes = {}
    for scene in SCENES:
        items = [x for x in records if x["scene"] == scene]
        scenes[scene] = {m: {"mean": float(np.mean([x["summary"][m] for x in items])), "std": float(np.std([x["summary"][m] for x in items], ddof=1))} for m in ("clean_oa","seen_mean_oa","unseen_mean_oa")}
        scenes[scene]["delta_vs_b0"] = {m: {"mean": float(np.mean([x["delta_vs_b0"][m] for x in items])), "std": float(np.std([x["delta_vs_b0"][m] for x in items], ddof=1))} for m in ("clean_oa","seen_mean_oa","unseen_mean_oa")}
        scenes[scene]["delta_vs_cma"] = {m: {"mean": float(np.mean([x["delta_vs_cma"][m] for x in items])), "std": float(np.std([x["delta_vs_cma"][m] for x in items], ddof=1))} for m in ("clean_oa","seen_mean_oa","unseen_mean_oa")}
    return {"status": "completed", "scope": "post_hoc_frozen_classifier_only_baseline_extension", "test_metrics_used": True, "records": 27, "scenes": scenes, "records_detail": records}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    src, base = sources()
    inputs = [manifest(x) for x in src]
    if args.preflight_only:
        print(json.dumps({"status": "PASS", "sources": len(src), "test_metrics_used": False}, indent=2)); return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    run_dir = args.run_dir.resolve()
    state_path, input_path = run_dir / "resume_state.json", run_dir / "sealed_input_manifest.json"
    global STATE
    if args.resume:
        frozen = read(input_path)
        if frozen.get("sources") != inputs:
            raise ValueError("Input manifest mismatch; resume forbidden")
        STATE = read(state_path)
    else:
        if run_dir.exists():
            raise FileExistsError(run_dir)
        run_dir.mkdir(parents=True)
        frozen = {"protocol": "one_time_classifier_only_replication_extension", "created_utc": datetime.now(timezone.utc).isoformat(), "test_metrics_used": False, "base_replication_results_sha256": sha(resolve_asset_path(PROJECT_ROOT / "reports/spatial_replication/cma_v1_spatial_replication_results.json")), "sources": inputs}
        write(input_path, frozen)
        STATE = {"test_metrics_used": True, "partial": {}, "records": []}
        write(state_path, STATE)
    done = {key(x["scene"], x["fold"], int(x["initialization"])) for x in STATE["records"]}
    for source in src:
        ident = key(source["scene"], source["fold"], source["init"])
        if ident in done:
            continue
        partial = STATE["partial"].setdefault(ident, {})
        record = run_source(source, partial, state_path)
        STATE["records"].append(record); STATE["partial"].pop(ident, None); write(state_path, STATE)
    report = aggregate(STATE["records"])
    out = resolve_asset_path(PROJECT_ROOT / "reports/final_baselines")
    paths = [out / "classifier_only_replication_results.json", out / "classifier_only_replication_results.csv", out / "classifier_only_replication_results.md"]
    if any(x.exists() for x in paths):
        raise FileExistsError("Classifier-only formal output exists")
    write(paths[0], report)
    with paths[1].open("x", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["scene","fold","init","clean_delta_vs_b0_pp","seen_delta_vs_b0_pp","unseen_delta_vs_b0_pp","seen_delta_vs_cma_pp"])
        for x in report["records_detail"]: w.writerow([x["scene"],x["fold"],x["initialization"],*(100*x["delta_vs_b0"][m] for m in ("clean_oa","seen_mean_oa","unseen_mean_oa")),100*x["delta_vs_cma"]["seen_mean_oa"]])
    rows = []
    for scene, d in report["scenes"].items():
        rows.append(f"| {scene} | {100*d['delta_vs_b0']['clean_oa']['mean']:+.2f} +/- {100*d['delta_vs_b0']['clean_oa']['std']:.2f} | {100*d['delta_vs_b0']['seen_mean_oa']['mean']:+.2f} +/- {100*d['delta_vs_b0']['seen_mean_oa']['std']:.2f} | {100*d['delta_vs_b0']['unseen_mean_oa']['mean']:+.2f} +/- {100*d['delta_vs_b0']['unseen_mean_oa']['std']:.2f} |")
    paths[2].write_text("# Classifier-Only Baseline — Independent Spatial Replication\n\n| Scene | Clean delta vs B0 (pp) | Seen delta vs B0 (pp) | Unseen delta vs B0 (pp) |\n|---|---:|---:|---:|\n" + "\n".join(rows) + "\n\nThis post-hoc baseline extension did not alter CMA-v1, checkpoints, splits, or corruption masks.\n", encoding="utf-8")
    write(run_dir / "evaluation_complete.json", {"status": "completed", "records": 27, "test_metrics_used": True})
    print(json.dumps({"status": "completed", "records": 27, "output": str(out)}))


if __name__ == "__main__":
    main()
