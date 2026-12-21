"""Seal, evaluate, and aggregate the HIIL baseline on fixed-mask reserved tests."""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

import numpy as np
import torch

import evaluate_final_model_confirmation as final
import evaluate_jprs_fixed_mask_metrics as fixed
from lambda_mamba.engine.metrics import classification_metrics
from lambda_mamba.models.hiil import HIILCenterMamba
from run_phase10_sensor_response import PROJECT_ROOT, move_view, seed_everything
from seal_hiil_baseline_protocol import MANIFEST as TRAINING_PROTOCOL, validate as validate_training_protocol


OUT = resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/hiil_baseline_v1")
EVALUATION_MANIFEST = OUT / "hiil_evaluation_manifest.json"
FORMAL_ROOT = resolve_asset_path(PROJECT_ROOT / "runs/jprs_hiil_formal")
PROTOCOL = "jprs_hiil_fixed_mask_test_v1"
METRICS = ("oa", "aa", "macro_f1", "kappa")
BOOTSTRAP_SEED = 20260917
BOOTSTRAP_RESAMPLES = 10_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()


def _source_key(source: dict[str, Any]) -> tuple[str, int, int]:
    return (
        str(source["key"]["scene"]),
        int(str(source["key"]["fold"]).rsplit("_", 1)[1]),
        int(source["key"]["initialization"]),
    )


def _formal_report(source: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    scene, fold, seed = _source_key(source)
    directory = FORMAL_ROOT / scene / f"rep_fold_{fold}" / f"init_{seed}"
    matches: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(directory.glob("*/validation_report.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        if (
            document.get("status") == "COMPLETED_VALIDATION_ONLY"
            and document.get("scope") == "formal_training"
            and document.get("test_data_accessed") is False
            and int(document.get("steps", -1)) == 4800
        ):
            matches.append((path, document))
    if len(matches) != 1:
        raise ValueError(f"Expected one formal HIIL report for {(scene, fold, seed)}, found {len(matches)}")
    return matches[0]


def _checkpoint_inventory(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    inventory = []
    for source in sources:
        report_path, report = _formal_report(source)
        checkpoint = resolve_asset_path(report["checkpoint"])
        if not checkpoint.is_file() or sha256(checkpoint) != report["checkpoint_sha256"]:
            raise ValueError(f"HIIL checkpoint hash mismatch: {checkpoint}")
        scene, fold, seed = _source_key(source)
        inventory.append({
            "scene": scene, "fold": fold, "model_seed": seed,
            "split_sha256": source["split_sha256"],
            "report_path": str(report_path.relative_to(PROJECT_ROOT)),
            "report_sha256": sha256(report_path),
            "checkpoint_path": str(checkpoint.relative_to(PROJECT_ROOT)),
            "checkpoint_sha256": sha256(checkpoint),
        })
    return inventory


def seal() -> None:
    if EVALUATION_MANIFEST.exists():
        document = validate_evaluation_manifest()
        print(json.dumps({"status": "ALREADY_SEALED", "manifest_sha256": document["manifest_sha256"]}, indent=2))
        return
    training = validate_training_protocol()
    fixed_manifest = fixed.validate_manifest()
    sources = final._center_sources()
    if len(sources) != 27:
        raise ValueError("Expected 27 frozen CenterMamba sources")
    document = {
        "protocol_version": PROTOCOL,
        "status": "SEALED_BEFORE_HIIL_RESERVED_TEST_METRICS",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "test_metrics_opened": False,
        "training_protocol": {"path": str(TRAINING_PROTOCOL.relative_to(PROJECT_ROOT)), "sha256": sha256(TRAINING_PROTOCOL), "semantic_sha256": training["manifest_sha256"]},
        "training_protocol_amendment": training.get("pretest_amendment"),
        "fixed_mask_protocol": {"path": str(fixed.MANIFEST.relative_to(PROJECT_ROOT)), "sha256": sha256(fixed.MANIFEST), "semantic_sha256": fixed_manifest["semantic_sha256"]},
        "mask_seeds": list(fixed_manifest["mask_seeds"]),
        "conditions": fixed_manifest["controlled_conditions"],
        "checkpoint_inventory": _checkpoint_inventory(sources),
        "evaluator": {"path": str(Path(__file__).resolve().relative_to(PROJECT_ROOT)), "sha256": sha256(Path(__file__).resolve())},
        "hiil_module": {"path": "src/lambda_mamba/models/hiil.py", "sha256": sha256(resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/models/hiil.py"))},
        "aggregation": {
            "mask_seeds": "average five fixed masks within initialization",
            "model_seeds": "average three initializations within fold",
            "folds": "descriptive average within scene; test centers overlap",
            "independent_cluster": "scene",
            "overall": "equal mean across three scenes",
            "bootstrap": f"paired scene-cluster bootstrap, {BOOTSTRAP_RESAMPLES} resamples, seed {BOOTSTRAP_SEED}",
        },
    }
    document["manifest_sha256"] = canonical(document)
    EVALUATION_MANIFEST.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (OUT / "hiil_evaluation_manifest.md").write_text(
        "# Sealed HIIL reserved-test evaluation\n\n"
        f"- Protocol: `{PROTOCOL}`\n"
        f"- Semantic SHA-256: `{document['manifest_sha256']}`\n"
        f"- File SHA-256: `{sha256(EVALUATION_MANIFEST)}`\n"
        "- 27/27 validation-only checkpoints were complete before this seal.\n"
        "- The same five fixed masks used for the frozen B0/CMA audit are reused.\n"
        "- No reserved-test metric was opened before sealing.\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "SEALED", "manifest_sha256": document["manifest_sha256"], "file_sha256": sha256(EVALUATION_MANIFEST)}, indent=2))


def validate_evaluation_manifest() -> dict[str, Any]:
    document = json.loads(EVALUATION_MANIFEST.read_text(encoding="utf-8"))
    semantic = document.pop("manifest_sha256")
    if canonical(document) != semantic:
        raise ValueError("HIIL evaluation manifest semantic hash mismatch")
    document["manifest_sha256"] = semantic
    for field in ("training_protocol", "fixed_mask_protocol", "evaluator", "hiil_module"):
        item = document[field]
        if sha256(resolve_asset_path(PROJECT_ROOT / item["path"])) != item["sha256"]:
            raise ValueError(f"Sealed dependency changed: {field}")
    amendment = document.get("training_protocol_amendment")
    if amendment is not None and sha256(resolve_asset_path(PROJECT_ROOT / amendment["path"])) != amendment["sha256"]:
        raise ValueError("Sealed dependency changed: training_protocol_amendment")
    for item in document["checkpoint_inventory"]:
        if sha256(resolve_asset_path(PROJECT_ROOT / item["checkpoint_path"])) != item["checkpoint_sha256"]:
            raise ValueError(f"Sealed HIIL checkpoint changed: {item['checkpoint_path']}")
        if sha256(resolve_asset_path(PROJECT_ROOT / item["report_path"])) != item["report_sha256"]:
            raise ValueError(f"Sealed HIIL report changed: {item['report_path']}")
    return document


def preflight() -> None:
    training = validate_training_protocol()
    sources = final._center_sources()
    complete = 0
    for source in sources:
        try:
            _formal_report(source)
            complete += 1
        except ValueError:
            pass
    print(json.dumps({
        "status": "PREFLIGHT_ONLY", "test_dataset_constructed": False,
        "training_protocol": training["manifest_sha256"], "formal_units_complete": complete,
        "formal_units_required": 27, "evaluator_sha256": sha256(Path(__file__).resolve()),
    }, indent=2))


def _load_hiil(source: dict[str, Any], clean, device: torch.device) -> HIILCenterMamba:
    _, report = _formal_report(source)
    method = report["method"]
    model = HIILCenterMamba(
        input_wavelength_nm=clean.scene.wavelength_nm,
        band_mean=clean.band_mean,
        band_std=clean.band_std,
        output_wavelength_min=float(method["output_wavelength_min_nm"]),
        output_wavelength_max=float(method["output_wavelength_max_nm"]),
        tree_depth=int(method["tree_depth"]),
        acceptable_missing=float(method["acceptable_missing"]),
        hidden_dim=64,
        num_classes=int(source["data"]["num_classes"]),
        softmax_mode="legacy_explicit",
    ).to(device)
    payload = torch.load(resolve_asset_path(report["checkpoint"]), map_location="cpu")
    if payload.get("step") != 4800 or payload.get("split_sha256") != source["split_sha256"]:
        raise ValueError("HIIL checkpoint metadata mismatch")
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    return model


def _metrics(truth: list[np.ndarray], prediction: list[np.ndarray], loss_sum: float, classes: int) -> dict[str, Any]:
    y = np.concatenate(truth)
    p = np.concatenate(prediction)
    result = classification_metrics(y, p, classes)
    result["loss"] = float(loss_sum / len(y))
    result["samples"] = int(len(y))
    return result


@torch.inference_mode()
def _eval_clean(model: HIILCenterMamba, b0, dataset, device: torch.device, classes: int) -> tuple[dict[str, Any], dict[str, Any]]:
    truth: list[np.ndarray] = []
    prediction: list[np.ndarray] = []
    loss_sum = 0.0
    count = mismatch = hiil_correct = b0_correct = 0
    valid_sum = 0.0
    for batch in fixed._loader(dataset):
        x, _, mask, y = move_view(batch, device)
        logits, validity = model(x, mask, return_input_validity=True)
        b0_logits = b0(x)
        hiil_prediction = logits.argmax(dim=-1)
        b0_prediction = b0_logits.argmax(dim=-1)
        truth.append(y.cpu().numpy())
        prediction.append(hiil_prediction.cpu().numpy())
        loss_sum += float(torch.nn.functional.cross_entropy(logits, y, reduction="sum"))
        count += len(y)
        mismatch += int((hiil_prediction != b0_prediction).sum().item())
        hiil_correct += int((hiil_prediction == y).sum().item())
        b0_correct += int((b0_prediction == y).sum().item())
        valid_sum += float(validity.float().mean(dim=1).sum().item())
    result = _metrics(truth, prediction, loss_sum, classes)
    result["hiil_valid_output_fraction_mean"] = valid_sum / count
    audit = {
        "samples": count, "prediction_mismatches": mismatch,
        "prediction_mismatch_rate": mismatch / count,
        "hiil_clean_oa": hiil_correct / count, "matched_b0_clean_oa": b0_correct / count,
        "delta_clean_oa": (hiil_correct - b0_correct) / count,
        "exact_clean_equivalence": mismatch == 0,
    }
    return result, audit


@torch.inference_mode()
def _eval_multiseed(
    model: HIILCenterMamba,
    dataset: fixed.MultiSeedCorruptionDataset,
    device: torch.device,
    classes: int,
    seeds: list[int],
) -> dict[int, dict[str, Any]]:
    truth = {seed: [] for seed in seeds}
    prediction = {seed: [] for seed in seeds}
    losses = {seed: 0.0 for seed in seeds}
    valid_sum = {seed: 0.0 for seed in seeds}
    counts = {seed: 0 for seed in seeds}
    for batches in fixed._loader(dataset, multiseed=True):
        sizes = [int(batch["y"].numel()) for batch in batches]
        x = torch.cat([batch["x"] for batch in batches]).to(device, non_blocking=True)
        mask = torch.cat([batch["band_valid_mask"] for batch in batches]).to(device, non_blocking=True)
        y = torch.cat([batch["y"] for batch in batches]).to(device, non_blocking=True)
        logits, validity = model(x, mask, return_input_validity=True)
        offset = 0
        for seed, size in zip(seeds, sizes):
            sl = slice(offset, offset + size)
            target = y[sl]
            truth[seed].append(target.cpu().numpy())
            prediction[seed].append(logits[sl].argmax(dim=-1).cpu().numpy())
            losses[seed] += float(torch.nn.functional.cross_entropy(logits[sl], target, reduction="sum"))
            valid_sum[seed] += float(validity[sl].float().mean(dim=1).sum().item())
            counts[seed] += size
            offset += size
    result = {}
    for seed in seeds:
        result[seed] = _metrics(truth[seed], prediction[seed], losses[seed], classes)
        result[seed]["hiil_valid_output_fraction_mean"] = valid_sum[seed] / counts[seed]
    return result


def _unit_path(source: dict[str, Any]) -> Path:
    scene, fold, seed = _source_key(source)
    return OUT / "units" / scene / f"fold_{fold}" / f"model_seed_{seed}.json"


def evaluate(max_units: int | None) -> None:
    manifest = validate_evaluation_manifest()
    seeds = [int(seed) for seed in manifest["mask_seeds"]]
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    completed_now = 0
    sources = final._center_sources()
    for index, source in enumerate(sources, start=1):
        path = _unit_path(source)
        if path.exists():
            continue
        if max_units is not None and completed_now >= max_units:
            break
        scene, fold, model_seed = _source_key(source)
        print(json.dumps({"event": "unit_start", "index": index, "total": len(sources), "scene": scene, "fold": fold, "model_seed": model_seed}), flush=True)
        zero, _, _ = final.center_primary.make_test_datasets(source)
        clean = zero["clean"]
        classes = int(source["data"]["num_classes"])
        seed_everything(model_seed)
        model = _load_hiil(source, clean, device)
        cma = final.prior_mask.load_mask_only(source, clean, device)
        clean_metrics, audit = _eval_clean(model, cma.backbone, clean, device, classes)
        records = [{
            "backbone": "CenterMamba", "scene": scene, "fold": fold, "model_seed": model_seed,
            "domain": "clean", "family": "clean", "condition": "clean", "mask_seed": None,
            "model": "hiil", "metrics": clean_metrics,
        }]
        for condition, (kind, severity, family) in fixed.CONTROLLED.items():
            dataset = fixed.MultiSeedCorruptionDataset(clean, corruption=kind, severity=severity, seeds=seeds)
            results = _eval_multiseed(model, dataset, device, classes, seeds)
            for mask_seed in seeds:
                records.append({
                    "backbone": "CenterMamba", "scene": scene, "fold": fold, "model_seed": model_seed,
                    "domain": "controlled", "family": family, "condition": condition,
                    "mask_seed": mask_seed, "model": "hiil", "metrics": results[mask_seed],
                })
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "status": "COMPLETE", "unit": {"scene": scene, "fold": fold, "model_seed": model_seed},
            "split_sha256": source["split_sha256"], "clean_drift": audit, "records": records,
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        completed_now += 1
        del model, cma
        torch.cuda.empty_cache()
        print(json.dumps({"event": "unit_complete", "scene": scene, "fold": fold, "model_seed": model_seed}), flush=True)
    remaining = sum(not _unit_path(source).exists() for source in sources)
    print(json.dumps({"status": "EVALUATION_YIELD", "completed_now": completed_now, "remaining": remaining}, indent=2))


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if path.exists():
        raise FileExistsError(path)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _avg(rows: Iterable[dict[str, Any]], metric: str) -> float:
    return mean(float(row[metric]) for row in rows)


def _bootstrap(values: list[float], offset: int) -> tuple[float, float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED + offset)
    data = np.asarray(values, dtype=np.float64)
    samples = data[rng.integers(0, len(data), size=(BOOTSTRAP_RESAMPLES, len(data)))].mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def aggregate() -> None:
    validate_evaluation_manifest()
    unit_paths = sorted((OUT / "units").glob("*/fold_*/model_seed_*.json"))
    if len(unit_paths) != 27:
        raise ValueError(f"Expected 27 HIIL evaluation units, found {len(unit_paths)}")
    hiil_rows: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    per_class: list[dict[str, Any]] = []
    confusion: list[dict[str, Any]] = []
    for path in unit_paths:
        document = json.loads(path.read_text(encoding="utf-8"))
        audits.append({**document["unit"], **document["clean_drift"]})
        for record in document["records"]:
            metrics = record["metrics"]
            scalar = {**{k: v for k, v in record.items() if k != "metrics"}, **{k: metrics[k] for k in (*METRICS, "loss", "samples", "hiil_valid_output_fraction_mean")}}
            hiil_rows.append(scalar)
            per_class.extend({**{k: v for k, v in scalar.items() if k not in (*METRICS, "loss", "samples")}, "class_index": i, "accuracy": value} for i, value in enumerate(metrics["per_class_accuracy"]))
            confusion.append({**{k: v for k, v in record.items() if k != "metrics"}, "confusion_matrix": metrics["confusion_matrix"]})

    prior_path = resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/fixed_mask_seed_evaluation_v1/metrics_raw.csv")
    with prior_path.open(newline="", encoding="utf-8") as handle:
        prior = [row for row in csv.DictReader(handle) if row["backbone"] == "CenterMamba" and row["domain"] in {"clean", "controlled"}]
    comparison = []
    for row in prior:
        converted = dict(row)
        for key in (*METRICS, "loss"):
            converted[key] = float(converted[key])
        converted["fold"] = int(converted["fold"])
        converted["model_seed"] = int(converted["model_seed"])
        converted["mask_seed"] = None if converted["mask_seed"] == "" else int(converted["mask_seed"])
        converted["samples"] = int(converted["samples"])
        comparison.append(converted)
    comparison.extend(hiil_rows)

    fold_rows: list[dict[str, Any]] = []
    families = (("clean", "clean"), ("controlled", "seen"), ("controlled", "unseen_severity"))
    for domain, family in families:
        for scene in ("hanchuan", "honghu", "salinas"):
            for fold in (1, 2, 3):
                for model in ("b0", "cma", "hiil"):
                    subset = [row for row in comparison if row["domain"] == domain and row["family"] == family and row["scene"] == scene and int(row["fold"]) == fold and row["model"] == model]
                    if not subset:
                        raise ValueError(f"Missing aggregate cell: {(domain, family, scene, fold, model)}")
                    fold_rows.append({"domain": domain, "family": family, "scene": scene, "fold": fold, "model": model, **{metric: _avg(subset, metric) for metric in METRICS}})

    scene_rows: list[dict[str, Any]] = []
    for domain, family in families:
        for scene in ("hanchuan", "honghu", "salinas"):
            for model in ("b0", "cma", "hiil"):
                subset = [row for row in fold_rows if row["domain"] == domain and row["family"] == family and row["scene"] == scene and row["model"] == model]
                scene_rows.append({"domain": domain, "family": family, "scene": scene, "model": model, **{metric: _avg(subset, metric) for metric in METRICS}})

    summary_rows: list[dict[str, Any]] = []
    for family_index, (domain, family) in enumerate(families):
        row: dict[str, Any] = {"domain": domain, "family": family, "independent_scenes": 3}
        for metric_index, metric in enumerate(METRICS):
            for model in ("b0", "cma", "hiil"):
                subset = [item for item in scene_rows if item["domain"] == domain and item["family"] == family and item["model"] == model]
                row[f"{model}_{metric}"] = _avg(subset, metric)
            for comparator in ("b0", "cma"):
                scene_deltas = []
                fold_deltas = []
                for scene in ("hanchuan", "honghu", "salinas"):
                    hiil = next(item[metric] for item in scene_rows if item["domain"] == domain and item["family"] == family and item["scene"] == scene and item["model"] == "hiil")
                    base = next(item[metric] for item in scene_rows if item["domain"] == domain and item["family"] == family and item["scene"] == scene and item["model"] == comparator)
                    scene_deltas.append(float(hiil - base))
                for scene in ("hanchuan", "honghu", "salinas"):
                    for fold in (1, 2, 3):
                        hiil = next(item[metric] for item in fold_rows if item["domain"] == domain and item["family"] == family and item["scene"] == scene and item["fold"] == fold and item["model"] == "hiil")
                        base = next(item[metric] for item in fold_rows if item["domain"] == domain and item["family"] == family and item["scene"] == scene and item["fold"] == fold and item["model"] == comparator)
                        fold_deltas.append(float(hiil - base))
                low, high = _bootstrap(scene_deltas, family_index * 100 + metric_index * 10 + (0 if comparator == "b0" else 1))
                prefix = f"hiil_minus_{comparator}_{metric}"
                row[prefix] = mean(scene_deltas)
                row[f"{prefix}_ci95_low"] = low
                row[f"{prefix}_ci95_high"] = high
                row[f"{prefix}_positive_scenes"] = sum(value > 0 for value in scene_deltas)
                row[f"{prefix}_positive_folds_descriptive"] = sum(value > 0 for value in fold_deltas)
        summary_rows.append(row)

    _csv(OUT / "hiil_metrics_raw.csv", hiil_rows)
    _csv(OUT / "hiil_per_class_accuracy.csv", per_class)
    (OUT / "hiil_confusion_matrices.json").write_text(json.dumps(confusion, indent=2) + "\n", encoding="utf-8")
    _csv(OUT / "hiil_clean_drift_audit.csv", audits)
    _csv(OUT / "hiil_comparison_metrics_raw.csv", comparison)
    _csv(OUT / "hiil_fold_summary.csv", fold_rows)
    _csv(OUT / "hiil_scene_summary.csv", scene_rows)
    _csv(OUT / "hiil_family_summary.csv", summary_rows)

    lines = ["# HIIL missing-band baseline — sealed fixed-mask results", ""]
    for row in summary_rows:
        lines.extend([
            f"## {row['family']}", "",
            "| Model | OA | AA | Macro-F1 | Kappa |",
            "|---|---:|---:|---:|---:|",
            *[f"| {model.upper()} | {100*row[f'{model}_oa']:.2f} | {100*row[f'{model}_aa']:.2f} | {100*row[f'{model}_macro_f1']:.2f} | {100*row[f'{model}_kappa']:.2f} |" for model in ("b0", "cma", "hiil")],
            "",
            f"HIIL − B0 OA: **{100*row['hiil_minus_b0_oa']:+.2f} pp** (95% scene-cluster CI {100*row['hiil_minus_b0_oa_ci95_low']:+.2f} to {100*row['hiil_minus_b0_oa_ci95_high']:+.2f}); positive scenes {row['hiil_minus_b0_oa_positive_scenes']}/3, folds {row['hiil_minus_b0_oa_positive_folds_descriptive']}/9.",
            f"HIIL − CMA OA: **{100*row['hiil_minus_cma_oa']:+.2f} pp** (95% scene-cluster CI {100*row['hiil_minus_cma_oa_ci95_low']:+.2f} to {100*row['hiil_minus_cma_oa_ci95_high']:+.2f}); positive scenes {row['hiil_minus_cma_oa_positive_scenes']}/3, folds {row['hiil_minus_cma_oa_positive_folds_descriptive']}/9.", "",
        ])
    mismatch = mean(float(row["prediction_mismatch_rate"]) for row in audits)
    clean_delta = mean(float(row["delta_clean_oa"]) for row in audits)
    lines.extend([
        "## Clean-behavior audit", "",
        f"Mean clean prediction mismatch versus matched B0: **{100*mismatch:.2f}%**.",
        f"Mean clean OA change versus matched B0: **{100*clean_delta:+.2f} pp**.",
        "HIIL is a separately trained robust classifier and does not provide exact clean-function preservation; CMA and HIIL therefore answer different deployment constraints.", "",
        "Spatial-fold positive counts are descriptive only because folds within a scene have overlapping test centers. Confidence intervals use scenes as independent clusters.", "",
    ])
    (OUT / "hiil_summary.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "hiil_evaluation_complete.json").write_text(json.dumps({
        "status": "COMPLETE", "created_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_manifest_sha256": sha256(EVALUATION_MANIFEST), "units": 27,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "summary": str(OUT / "hiil_summary.md")}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "seal", "evaluate", "aggregate"))
    parser.add_argument("--max-units", type=int, default=None)
    args = parser.parse_args()
    if args.command == "preflight":
        preflight()
    elif args.command == "seal":
        seal()
    elif args.command == "evaluate":
        evaluate(args.max_units)
    else:
        aggregate()


if __name__ == "__main__":
    main()
