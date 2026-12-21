"""JPRS revision audit with mask seeds separated from model initialization.

This evaluator is intentionally additive: it reads the frozen B0/CMA checkpoints
and the sealed realistic-degradation protocol, but never mutates either.  A new
manifest must be sealed before test inference.  Controlled corruptions use five
hash-derived mask seeds shared by every model initialization.  Statistical
summaries treat scenes, not the overlapping spatial folds, as the independent
clusters.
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
from torch.utils.data import DataLoader, Dataset

import evaluate_final_model_confirmation as final
import evaluate_realistic_degradation_protocol as realistic
import evaluate_spectralformer_cma_test as spectral_test
from lambda_mamba.data.corruptions import FixedGridSpectralCorruptionDataset
from lambda_mamba.data.envi_dataset import (
    HyperspectralPatchDataset,
    collate_hyperspectral,
    compute_band_statistics,
)
from lambda_mamba.engine.metrics import classification_metrics
from lambda_mamba.models.conditional_missingness_adapter import ConditionalMissingnessAdapter
from lambda_mamba.models.spectralformer_adapter import SpectralFormerAdapter
from run_phase10_sensor_response import move_view, seed_everything


PROJECT_ROOT = final.training.PROJECT_ROOT
OUT = resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/fixed_mask_seed_evaluation_v1")
MANIFEST = OUT / "fixed_mask_seed_protocol_manifest.json"
PROTOCOL_ID = "cma_jprs_fixed_mask_seed_metrics_v1"
BASE_BATCH_SIZE = 16
NUM_WORKERS = 3
BOOTSTRAP_SEED = 20260917
BOOTSTRAP_RESAMPLES = 10_000
MODEL_NAMES = ("b0", "cma")
METRIC_NAMES = ("oa", "aa", "macro_f1", "kappa")
CONTROLLED = {
    "random_drop_30": ("random_drop", 0.30, "seen"),
    "contiguous_drop_20": ("contiguous_drop", 0.20, "seen"),
    "random_drop_10": ("random_drop", 0.10, "unseen_severity"),
    "random_drop_50": ("random_drop", 0.50, "unseen_severity"),
    "contiguous_drop_10": ("contiguous_drop", 0.10, "unseen_severity"),
    "contiguous_drop_30": ("contiguous_drop", 0.30, "unseen_severity"),
}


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


def _write_state(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _fixed_mask_seeds() -> list[int]:
    seeds = []
    for index in range(5):
        digest = hashlib.sha256(f"{PROTOCOL_ID}|mask-seed|{index}".encode()).digest()
        seeds.append(int.from_bytes(digest[:4], "little") % (2**31 - 1) + 1)
    if len(set(seeds)) != 5:
        raise RuntimeError("Hash-derived mask seeds collided")
    return seeds


def _dependency_paths() -> dict[str, Path]:
    return {
        "evaluator": Path(__file__).resolve(),
        "final_confirmation_evaluator": resolve_asset_path(final.__file__).resolve(),
        "corruption_implementation": resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/data/corruptions.py"),
        "cma_implementation": resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/models/conditional_missingness_adapter.py"),
        "metric_implementation": resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/engine/metrics.py"),
    }


def _source_inventory() -> dict[str, Any]:
    sealed = resolve_asset_path(PROJECT_ROOT / "final_model_confirmation/sealed_evaluation_manifest.json")
    realistic_manifest = resolve_asset_path(PROJECT_ROOT / "final_evidence/realistic_degradation/realistic_degradation_protocol_manifest.json")
    if not sealed.exists() or not realistic_manifest.exists():
        raise FileNotFoundError("Required frozen evidence manifest is missing")
    final._validate_evaluation_manifest(sealed)
    realistic_document, _ = realistic.validate_protocol(realistic_manifest)
    if realistic_document.get("manifest_sha256") != "05e01ba29525f5f0d690a42123bfe4ca9ffa82604b988f92816ec028a3d364bc":
        raise ValueError("Realistic degradation protocol semantic hash drift")
    document = _read(sealed)
    return {
        "final_confirmation_manifest": {
            "path": str(sealed.relative_to(PROJECT_ROOT)),
            "sha256": _sha256(sealed),
        },
        "realistic_degradation_manifest": {
            "path": str(realistic_manifest.relative_to(PROJECT_ROOT)),
            "file_sha256": _sha256(realistic_manifest),
            "semantic_sha256": realistic_document["manifest_sha256"],
        },
        "center_records": document["center_records"],
        "spectralformer_records": document["spectralformer_records"],
    }


def _manifest_payload() -> dict[str, Any]:
    inventory = _source_inventory()
    return {
        "status": "SEALED_BEFORE_JPRS_REVISION_TEST_INFERENCE",
        "protocol_id": PROTOCOL_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method_state": "frozen_mask_only_cma_v1_no_retraining_no_hyperparameter_changes",
        "purpose": "separate model-initialization and corruption-mask variation and complete classification metrics",
        "mask_seeds": _fixed_mask_seeds(),
        "mask_seed_generation_rule": "uint32_le(SHA256(protocol_id|mask-seed|index)[0:4]) mod (2^31-1) + 1 for index=0..4",
        "model_initialization_seeds": [20260911, 20260912, 20260913],
        "controlled_conditions": {
            name: {"corruption": kind, "severity": severity, "claim_group": family}
            for name, (kind, severity, family) in CONTROLLED.items()
        },
        "realistic_conditions": "unchanged sealed cma_v1_realistic_degradation_v1 masks; evaluated on CenterMamba",
        "pairing": "B0 and CMA share every scene/fold/model-seed/mask-seed realization",
        "inference_batch_size": BASE_BATCH_SIZE,
        "statistics": {
            "independent_cluster": "scene",
            "fold_role": "descriptive only because test centers overlap across folds",
            "fold_aggregation": "average 3 model initialization seeds and 5 fixed mask seeds",
            "scene_aggregation": "equal mean over the 3 spatial folds",
            "overall_aggregation": "equal mean over the 3 scenes",
            "bootstrap": f"paired scene-cluster bootstrap, {BOOTSTRAP_RESAMPLES} resamples, seed {BOOTSTRAP_SEED}",
        },
        "metrics": ["OA", "AA", "Macro-F1", "Kappa", "per-class accuracy", "confusion matrix", "cross-entropy loss"],
        "clean_equivalence": [
            "prediction mismatch rate",
            "maximum clean logit difference",
            "clean gate maximum",
            "gated adapter output maximum",
        ],
        "source_inventory": inventory,
        "dependency_sha256": {
            name: {"path": str(path.relative_to(PROJECT_ROOT)), "sha256": _sha256(path)}
            for name, path in _dependency_paths().items()
        },
    }


def seal() -> None:
    if MANIFEST.exists():
        validate_manifest()
        print(json.dumps({"status": "ALREADY_SEALED", "manifest_sha256": _sha256(MANIFEST)}, indent=2))
        return
    payload = _manifest_payload()
    payload["semantic_sha256"] = _canonical(payload)
    _write_new_json(MANIFEST, payload)
    lines = [
        "# Fixed-mask-seed JPRS revision protocol",
        "",
        f"- Protocol: `{PROTOCOL_ID}`",
        f"- Semantic SHA-256: `{payload['semantic_sha256']}`",
        f"- File SHA-256: `{_sha256(MANIFEST)}`",
        f"- Frozen mask seeds: `{payload['mask_seeds']}`",
        "- CMA-v1 and every B0/CMA checkpoint remain frozen; no training occurs.",
        "- The same five masks are shared across all three model initializations.",
        "- Scenes are the inferential clusters; overlapping folds are descriptive replicates.",
        "",
        "This manifest was written before this evaluator opened any new test metrics.",
        "",
    ]
    _write_new(OUT / "fixed_mask_seed_protocol_manifest.md", "\n".join(lines))
    print(json.dumps({"status": "SEALED", "manifest_sha256": _sha256(MANIFEST), "mask_seeds": payload["mask_seeds"]}, indent=2))


def validate_manifest() -> dict[str, Any]:
    payload = _read(MANIFEST)
    if payload.get("status") != "SEALED_BEFORE_JPRS_REVISION_TEST_INFERENCE":
        raise ValueError("Unexpected JPRS revision manifest status")
    semantic = payload.pop("semantic_sha256")
    if _canonical(payload) != semantic:
        raise ValueError("JPRS revision manifest semantic hash mismatch")
    payload["semantic_sha256"] = semantic
    if payload.get("mask_seeds") != _fixed_mask_seeds():
        raise ValueError("Fixed mask seeds changed")
    for name, item in payload["dependency_sha256"].items():
        path = resolve_asset_path(PROJECT_ROOT / item["path"])
        if _sha256(path) != item["sha256"]:
            raise ValueError(f"Dependency changed after seal: {name}")
    source = payload["source_inventory"]
    for key in ("final_confirmation_manifest", "realistic_degradation_manifest"):
        item = source[key]
        expected = item.get("sha256", item.get("file_sha256"))
        if _sha256(resolve_asset_path(PROJECT_ROOT / item["path"])) != expected:
            raise ValueError(f"Frozen source manifest changed: {key}")
    return payload


class MultiSeedCorruptionDataset(Dataset[list[dict[str, Any]]]):
    def __init__(self, clean: Dataset, *, corruption: str, severity: float, seeds: list[int]) -> None:
        if corruption not in {"random_drop", "contiguous_drop"}:
            raise ValueError(f"Unsupported corruption: {corruption}")
        self.clean = clean
        self.corruption = corruption
        self.severity = float(severity)
        self.seeds = list(seeds)

    def __len__(self) -> int:
        return len(self.clean)

    def __getitem__(self, index: int) -> list[dict[str, Any]]:
        canonical = dict(self.clean[index])
        wavelength = canonical["wavelength_nm"].numpy()
        count = len(wavelength)
        outputs = []
        for seed in self.seeds:
            key = f"{seed}|{canonical['sample_id']}|{self.corruption}|{self.severity}".encode("utf-8")
            derived = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
            rng = np.random.default_rng(derived)
            if self.corruption == "random_drop":
                keep_count = max(8, int(round(count * (1.0 - self.severity))))
                keep = np.sort(rng.choice(count, size=keep_count, replace=False))
            else:
                span = float(wavelength[-1] - wavelength[0])
                drop_span = span * self.severity
                start = rng.uniform(float(wavelength[0]), float(wavelength[-1] - drop_span))
                keep = np.flatnonzero((wavelength < start) | (wavelength > start + drop_span))
                if len(keep) < 8:
                    raise ValueError("Contiguous corruption left too few bands")
            positions = torch.as_tensor(keep, dtype=torch.long)
            item = dict(canonical)
            item["x"] = torch.zeros_like(canonical["x"])
            item["x"].index_copy_(0, positions, canonical["x"].index_select(0, positions))
            item["band_valid_mask"] = torch.zeros(count, dtype=torch.bool)
            item["band_valid_mask"].index_fill_(0, positions, True)
            item["sample_id"] = f"{canonical['sample_id']}:{self.corruption}:{self.severity}:fixed_grid"
            item["corruption_representation"] = "canonical_grid_normalized_zero_fill"
            outputs.append(item)
        return outputs


def _multiseed_collate(batch: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    count = len(batch[0])
    if any(len(item) != count for item in batch):
        raise ValueError("Inconsistent multi-seed sample")
    return [collate_hyperspectral([item[seed_index] for item in batch]) for seed_index in range(count)]


def _loader(dataset: Dataset, *, multiseed: bool = False) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=BASE_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=_multiseed_collate if multiseed else collate_hyperspectral,
        pin_memory=True,
        persistent_workers=NUM_WORKERS > 0,
    )


def _metrics(truth: list[np.ndarray], prediction: list[np.ndarray], loss_sum: float, classes: int) -> dict[str, Any]:
    y = np.concatenate(truth)
    p = np.concatenate(prediction)
    result = classification_metrics(y, p, classes)
    result["loss"] = float(loss_sum / len(y))
    result["samples"] = int(len(y))
    return result


@torch.inference_mode()
def _eval_pair(model: torch.nn.Module, dataset: Dataset, device: torch.device, classes: int, *, clean: bool) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    model.eval()
    truth: list[np.ndarray] = []
    predictions = {name: [] for name in MODEL_NAMES}
    losses = {name: 0.0 for name in MODEL_NAMES}
    total = mismatches = 0
    diff_sum = maximum = gate_sum = gate_max = output_sum = output_max = 0.0
    for batch in _loader(dataset):
        x, wavelength, mask, y = move_view(batch, device)
        b0_logits = model.backbone(x)
        cma_logits, diagnostics = model(x, mask, wavelength, return_diagnostics=True)
        if not torch.isfinite(b0_logits).all() or not torch.isfinite(cma_logits).all():
            raise FloatingPointError("Non-finite logits")
        truth.append(y.cpu().numpy())
        predictions["b0"].append(b0_logits.argmax(-1).cpu().numpy())
        predictions["cma"].append(cma_logits.argmax(-1).cpu().numpy())
        losses["b0"] += float(torch.nn.functional.cross_entropy(b0_logits, y, reduction="sum"))
        losses["cma"] += float(torch.nn.functional.cross_entropy(cma_logits, y, reduction="sum"))
        total += int(y.numel())
        if clean:
            difference = (b0_logits - cma_logits).abs()
            mismatches += int((b0_logits.argmax(-1) != cma_logits.argmax(-1)).sum())
            diff_sum += float(difference.sum())
            maximum = max(maximum, float(difference.max()))
            gate_sum += float(diagnostics.gate.abs().sum())
            gate_max = max(gate_max, float(diagnostics.gate.abs().max()))
            output_sum += float(diagnostics.adapter_output_norm.abs().sum())
            output_max = max(output_max, float(diagnostics.adapter_output_norm.abs().max()))
    b0 = _metrics(truth, predictions["b0"], losses["b0"], classes)
    cma = _metrics(truth, predictions["cma"], losses["cma"], classes)
    audit = None
    if clean:
        audit = {
            "samples": total,
            "prediction_mismatches": mismatches,
            "prediction_mismatch_rate": mismatches / total,
            "max_clean_logit_difference": maximum,
            "mean_clean_logit_difference": diff_sum / (total * classes),
            "clean_gate_mean": gate_sum / total,
            "clean_gate_max": gate_max,
            "gated_adapter_output_norm_mean": output_sum / total,
            "gated_adapter_output_norm_max": output_max,
            "exact_equivalence": mismatches == 0 and maximum == 0.0 and gate_max == 0.0 and output_max == 0.0,
        }
    return b0, cma, audit


@torch.inference_mode()
def _eval_multiseed_pair(model: torch.nn.Module, dataset: MultiSeedCorruptionDataset, device: torch.device, classes: int, seeds: list[int]) -> dict[int, tuple[dict[str, Any], dict[str, Any]]]:
    model.eval()
    truth = {seed: [] for seed in seeds}
    predictions = {seed: {name: [] for name in MODEL_NAMES} for seed in seeds}
    losses = {seed: {name: 0.0 for name in MODEL_NAMES} for seed in seeds}
    for batches in _loader(dataset, multiseed=True):
        sizes = [int(batch["y"].numel()) for batch in batches]
        if len(batches) != len(seeds) or len(set(sizes)) != 1:
            raise ValueError("Unexpected multi-seed batch structure")
        x = torch.cat([batch["x"] for batch in batches]).to(device, non_blocking=True)
        wavelength = torch.cat([batch["wavelength_nm"] for batch in batches]).to(device, non_blocking=True)
        mask = torch.cat([batch["band_valid_mask"] for batch in batches]).to(device, non_blocking=True)
        y = torch.cat([batch["y"] for batch in batches]).to(device, non_blocking=True)
        b0_logits = model.backbone(x)
        cma_logits, _ = model(x, mask, wavelength, return_diagnostics=True)
        if not torch.isfinite(b0_logits).all() or not torch.isfinite(cma_logits).all():
            raise FloatingPointError("Non-finite logits")
        offset = 0
        for seed, size in zip(seeds, sizes):
            sl = slice(offset, offset + size)
            target = y[sl]
            truth[seed].append(target.cpu().numpy())
            for name, logits in (("b0", b0_logits[sl]), ("cma", cma_logits[sl])):
                predictions[seed][name].append(logits.argmax(-1).cpu().numpy())
                losses[seed][name] += float(torch.nn.functional.cross_entropy(logits, target, reduction="sum"))
            offset += size
    return {
        seed: (
            _metrics(truth[seed], predictions[seed]["b0"], losses[seed]["b0"], classes),
            _metrics(truth[seed], predictions[seed]["cma"], losses[seed]["cma"], classes),
        )
        for seed in seeds
    }


def _record_pair(meta: dict[str, Any], b0: dict[str, Any], cma: dict[str, Any]) -> list[dict[str, Any]]:
    return [{**meta, "model": name, "metrics": metrics} for name, metrics in (("b0", b0), ("cma", cma))]


def _center_unit(source: dict[str, Any], seeds: list[int], device: torch.device, masks: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    zero, _, _ = final.center_primary.make_test_datasets(source)
    clean = zero["clean"]
    scene = str(source["key"]["scene"])
    fold = int(str(source["key"]["fold"]).rsplit("_", 1)[1])
    model_seed = int(source["key"]["initialization"])
    classes = int(source["data"]["num_classes"])
    seed_everything(model_seed)
    model = final.prior_mask.load_mask_only(source, clean, device)
    records: list[dict[str, Any]] = []
    base_meta = {"backbone": "CenterMamba", "scene": scene, "fold": fold, "model_seed": model_seed}
    b0, cma, audit = _eval_pair(model, clean, device, classes, clean=True)
    if audit is None or not audit["exact_equivalence"]:
        raise RuntimeError(f"Clean equivalence failed: {scene}/fold-{fold}/{model_seed}")
    records.extend(_record_pair({**base_meta, "domain": "clean", "family": "clean", "condition": "clean", "mask_seed": None}, b0, cma))
    for condition, (kind, severity, family) in CONTROLLED.items():
        dataset = MultiSeedCorruptionDataset(clean, corruption=kind, severity=severity, seeds=seeds)
        results = _eval_multiseed_pair(model, dataset, device, classes, seeds)
        for mask_seed in seeds:
            b0, cma = results[mask_seed]
            records.extend(_record_pair({**base_meta, "domain": "controlled", "family": family, "condition": condition, "mask_seed": mask_seed}, b0, cma))
    for item in realistic.condition_records_for_source(source, masks):
        condition = str(item["degradation_condition"])
        dataset = realistic.FixedWavelengthMaskDataset(clean, item["masked_band_indices_0_based"], condition)
        b0, cma, _ = _eval_pair(model, dataset, device, classes, clean=False)
        records.extend(_record_pair({
            **base_meta,
            "domain": "realistic",
            "family": realistic.analysis_family(item),
            "condition": condition,
            "mask_seed": None,
            "actual_missing_ratio": float(item["actual_missing_ratio"]),
        }, b0, cma))
    del model
    torch.cuda.empty_cache()
    return {"status": "COMPLETE", "unit": base_meta, "split_sha256": source["split_sha256"], "clean_audit": audit, "records": records}


def _spectralformer_unit(source: dict[str, Any], seeds: list[int], device: torch.device) -> dict[str, Any]:
    scene_key = str(source["scene_key"])
    fold = int(source["fold"])
    model_seed = int(source["initialization_seed"])
    config, scene = spectral_test._load_scene(spectral_test.SCENE_CONFIGS[scene_key])
    split = spectral_test._load_train_test_split(resolve_asset_path(PROJECT_ROOT / source["split_path"]), source["split_sha256"])
    mean, std = compute_band_statistics(scene.cube, split["train"])
    clean = HyperspectralPatchDataset(
        scene,
        split["test"],
        patch_size=11,
        band_mean=mean,
        band_std=std,
        split_id=f"jprs-fixed-mask-test:{scene_key}:fold-{fold}",
    )
    classes = int(config["num_classes"])
    seed_everything(model_seed)
    backbone = SpectralFormerAdapter(
        num_bands=int(scene.cube.shape[-1]),
        patch_size=11,
        num_classes=classes,
        **spectral_test.ARCHITECTURE,
    )
    model = ConditionalMissingnessAdapter(backbone, feature_dim=64, bottleneck_dim=16, include_wavelength=False).to(device)
    checkpoint = final._sf_mask_checkpoint(source)
    payload = torch.load(checkpoint, map_location="cpu")
    if payload.get("step") != final.STEP or payload.get("split_sha256") != source["split_sha256"] or payload.get("include_wavelength") is not False:
        raise ValueError("SpectralFormer CMA checkpoint metadata mismatch")
    model.load_state_dict(payload["model"], strict=True)
    if model.trainable_parameter_count() != final.training.EXPECTED_PARAMS:
        raise ValueError("SpectralFormer parameter-budget drift")
    records: list[dict[str, Any]] = []
    base_meta = {"backbone": "SpectralFormer", "scene": scene_key, "fold": fold, "model_seed": model_seed}
    b0, cma, audit = _eval_pair(model, clean, device, classes, clean=True)
    if audit is None or not audit["exact_equivalence"]:
        raise RuntimeError(f"Clean equivalence failed: SpectralFormer/{scene_key}/fold-{fold}/{model_seed}")
    records.extend(_record_pair({**base_meta, "domain": "clean", "family": "clean", "condition": "clean", "mask_seed": None}, b0, cma))
    for condition, (kind, severity, family) in CONTROLLED.items():
        dataset = MultiSeedCorruptionDataset(clean, corruption=kind, severity=severity, seeds=seeds)
        results = _eval_multiseed_pair(model, dataset, device, classes, seeds)
        for mask_seed in seeds:
            b0, cma = results[mask_seed]
            records.extend(_record_pair({**base_meta, "domain": "controlled", "family": family, "condition": condition, "mask_seed": mask_seed}, b0, cma))
    del model
    torch.cuda.empty_cache()
    return {"status": "COMPLETE", "unit": base_meta, "split_sha256": source["split_sha256"], "clean_audit": audit, "records": records}


def _unit_path(backbone: str, scene: str, fold: int, model_seed: int) -> Path:
    return OUT / "units" / backbone.lower() / scene / f"fold_{fold}" / f"model_seed_{model_seed}.json"


def evaluate(backbone: str, max_units: int | None) -> None:
    manifest = validate_manifest()
    seeds = list(manifest["mask_seeds"])
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    protocol_path = resolve_asset_path(PROJECT_ROOT / manifest["source_inventory"]["realistic_degradation_manifest"]["path"])
    _, masks = realistic.validate_protocol(protocol_path)
    jobs: list[tuple[str, dict[str, Any]]] = []
    if backbone in {"centermamba", "all"}:
        jobs.extend(("centermamba", source) for source in final._center_sources())
    if backbone in {"spectralformer", "all"}:
        jobs.extend(("spectralformer", source) for source in final._sf_sources())
    completed_now = 0
    for index, (kind, source) in enumerate(jobs, 1):
        if kind == "centermamba":
            scene = str(source["key"]["scene"])
            fold = int(str(source["key"]["fold"]).rsplit("_", 1)[1])
            model_seed = int(source["key"]["initialization"])
        else:
            scene = str(source["scene_key"])
            fold = int(source["fold"])
            model_seed = int(source["initialization_seed"])
        path = _unit_path(kind, scene, fold, model_seed)
        if path.exists():
            continue
        if max_units is not None and completed_now >= max_units:
            break
        print(json.dumps({"event": "unit_start", "index": index, "total": len(jobs), "backbone": kind, "scene": scene, "fold": fold, "model_seed": model_seed}), flush=True)
        result = _center_unit(source, seeds, device, masks) if kind == "centermamba" else _spectralformer_unit(source, seeds, device)
        _write_new_json(path, result)
        completed_now += 1
        print(json.dumps({"event": "unit_complete", "backbone": kind, "scene": scene, "fold": fold, "model_seed": model_seed, "records": len(result["records"])}), flush=True)
    print(json.dumps({"status": "EVALUATION_YIELD", "completed_now": completed_now, "remaining": sum(not _unit_path(
        "centermamba" if kind == "centermamba" else "spectralformer",
        str(source["key"]["scene"]) if kind == "centermamba" else str(source["scene_key"]),
        int(str(source["key"]["fold"]).rsplit("_", 1)[1]) if kind == "centermamba" else int(source["fold"]),
        int(source["key"]["initialization"]) if kind == "centermamba" else int(source["initialization_seed"]),
    ).exists() for kind, source in jobs)}, indent=2), flush=True)


def _all_units() -> list[dict[str, Any]]:
    paths = sorted((OUT / "units").glob("*/*/fold_*/model_seed_*.json"))
    return [_read(path) for path in paths]


def _mean(values: Iterable[float]) -> float:
    data = list(values)
    return float(statistics.fmean(data))


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _paired_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    index: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for record in records:
        key = tuple(record.get(name) for name in ("backbone", "scene", "fold", "model_seed", "mask_seed", "domain", "family", "condition"))
        index.setdefault(key, {})[record["model"]] = record
    rows = []
    for key, pair in index.items():
        if set(pair) != set(MODEL_NAMES):
            raise ValueError(f"Unpaired record: {key}")
        row = {name: value for name, value in zip(("backbone", "scene", "fold", "model_seed", "mask_seed", "domain", "family", "condition"), key)}
        for metric in METRIC_NAMES:
            row[f"b0_{metric}"] = float(pair["b0"]["metrics"][metric])
            row[f"cma_{metric}"] = float(pair["cma"]["metrics"][metric])
            row[f"delta_{metric}"] = row[f"cma_{metric}"] - row[f"b0_{metric}"]
        rows.append(row)
    return rows


def _aggregate_rows(pairs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    expanded = list(pairs)
    for backbone in sorted({row["backbone"] for row in pairs}):
        for scene in sorted({row["scene"] for row in pairs if row["backbone"] == backbone}):
            for fold in sorted({row["fold"] for row in pairs if row["backbone"] == backbone and row["scene"] == scene}):
                subset = [row for row in pairs if row["backbone"] == backbone and row["scene"] == scene and row["fold"] == fold]
                identities = sorted({(row["model_seed"], row["mask_seed"]) for row in subset if row["domain"] == "controlled"})
                for model_seed, mask_seed in identities:
                    identity = [row for row in subset if row["model_seed"] == model_seed and row["mask_seed"] == mask_seed]
                    for family in ("seen", "unseen_severity"):
                        items = [row for row in identity if row["family"] == family]
                        if items:
                            item = {"backbone": backbone, "scene": scene, "fold": fold, "model_seed": model_seed, "mask_seed": mask_seed, "domain": "controlled", "family": family, "condition": f"{family}_aggregate"}
                            for metric in METRIC_NAMES:
                                for prefix in ("b0", "cma", "delta"):
                                    item[f"{prefix}_{metric}"] = _mean(row[f"{prefix}_{metric}"] for row in items)
                            expanded.append(item)
                if backbone == "CenterMamba":
                    for model_seed in sorted({row["model_seed"] for row in subset if row["domain"] == "realistic"}):
                        realistic_rows = [row for row in subset if row["domain"] == "realistic" and row["model_seed"] == model_seed]
                        family_items = []
                        for family in sorted({row["family"] for row in realistic_rows}):
                            items = [row for row in realistic_rows if row["family"] == family]
                            family_item = {"backbone": backbone, "scene": scene, "fold": fold, "model_seed": model_seed, "mask_seed": None, "domain": "realistic", "family": family, "condition": f"{family}_aggregate"}
                            for metric in METRIC_NAMES:
                                for prefix in ("b0", "cma", "delta"):
                                    family_item[f"{prefix}_{metric}"] = _mean(row[f"{prefix}_{metric}"] for row in items)
                            family_items.append(family_item)
                            expanded.append(family_item)
                        if family_items:
                            overall = {"backbone": backbone, "scene": scene, "fold": fold, "model_seed": model_seed, "mask_seed": None, "domain": "realistic", "family": "realistic_overall", "condition": "realistic_overall_aggregate"}
                            for metric in METRIC_NAMES:
                                for prefix in ("b0", "cma", "delta"):
                                    overall[f"{prefix}_{metric}"] = _mean(row[f"{prefix}_{metric}"] for row in family_items)
                            expanded.append(overall)
    aggregate_only = [row for row in expanded if str(row["condition"]).endswith("_aggregate")]
    fold_rows = []
    group_keys = sorted({(row["backbone"], row["scene"], row["fold"], row["domain"], row["family"], row["condition"]) for row in expanded})
    for key in group_keys:
        items = [row for row in expanded if (row["backbone"], row["scene"], row["fold"], row["domain"], row["family"], row["condition"]) == key]
        result = {name: value for name, value in zip(("backbone", "scene", "fold", "domain", "family", "condition"), key)}
        result["paired_replicates"] = len(items)
        for metric in METRIC_NAMES:
            for prefix in ("b0", "cma", "delta"):
                result[f"{prefix}_{metric}"] = _mean(row[f"{prefix}_{metric}"] for row in items)
        fold_rows.append(result)
    return aggregate_only, fold_rows


def _scene_rows(folds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    keys = sorted({(row["backbone"], row["scene"], row["domain"], row["family"], row["condition"]) for row in folds})
    for key in keys:
        items = [row for row in folds if (row["backbone"], row["scene"], row["domain"], row["family"], row["condition"]) == key]
        result = {name: value for name, value in zip(("backbone", "scene", "domain", "family", "condition"), key)}
        result["folds"] = len(items)
        for metric in METRIC_NAMES:
            for prefix in ("b0", "cma", "delta"):
                result[f"{prefix}_{metric}"] = _mean(row[f"{prefix}_{metric}"] for row in items)
        rows.append(result)
    return rows


def _bootstrap(values: list[float], seed_offset: int) -> tuple[float, float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED + seed_offset)
    array = np.asarray(values, dtype=float)
    sampled = array[rng.integers(0, len(array), size=(BOOTSTRAP_RESAMPLES, len(array)))].mean(axis=1)
    low, high = np.quantile(sampled, [0.025, 0.975])
    return float(low), float(high)


def aggregate() -> None:
    validate_manifest()
    units = _all_units()
    expected = {"CenterMamba": 27, "SpectralFormer": 27}
    counts = {name: sum(unit["unit"]["backbone"] == name for unit in units) for name in expected}
    if counts != expected:
        raise RuntimeError(f"Incomplete evaluation matrix: {counts}, expected {expected}")
    audits = [unit["clean_audit"] | unit["unit"] for unit in units]
    if not all(item["exact_equivalence"] for item in audits):
        raise RuntimeError("Clean equivalence audit failed")
    records = [record for unit in units for record in unit["records"]]
    scalar_rows = []
    per_class_rows = []
    confusion = []
    for record in records:
        metrics = record["metrics"]
        scalar_rows.append({**{key: value for key, value in record.items() if key != "metrics"}, **{key: metrics[key] for key in (*METRIC_NAMES, "loss", "samples")}})
        for index, accuracy in enumerate(metrics["per_class_accuracy"], 1):
            per_class_rows.append({**{key: value for key, value in record.items() if key != "metrics"}, "class_index": index, "accuracy": accuracy})
        confusion.append({**{key: value for key, value in record.items() if key != "metrics"}, "confusion_matrix": metrics["confusion_matrix"]})
    pairs = _paired_records(records)
    aggregate_pairs, folds = _aggregate_rows(pairs)
    scenes = _scene_rows(folds)
    primary = [row for row in scenes if row["condition"] in {"seen_aggregate", "unseen_severity_aggregate", "realistic_overall_aggregate"}]
    summary_rows = []
    for index, key in enumerate(sorted({(row["backbone"], row["domain"], row["family"], row["condition"]) for row in primary})):
        items = [row for row in primary if (row["backbone"], row["domain"], row["family"], row["condition"]) == key]
        result = {name: value for name, value in zip(("backbone", "domain", "family", "condition"), key)}
        result["independent_scenes"] = len(items)
        for metric in METRIC_NAMES:
            values = [row[f"delta_{metric}"] for row in items]
            low, high = _bootstrap(values, index * 17 + METRIC_NAMES.index(metric))
            result[f"b0_{metric}"] = _mean(row[f"b0_{metric}"] for row in items)
            result[f"cma_{metric}"] = _mean(row[f"cma_{metric}"] for row in items)
            result[f"delta_{metric}"] = _mean(values)
            result[f"delta_{metric}_ci95_low"] = low
            result[f"delta_{metric}_ci95_high"] = high
            result[f"positive_scenes_{metric}"] = sum(value > 0 for value in values)
        matching_folds = [row for row in folds if (row["backbone"], row["domain"], row["family"], row["condition"]) == key]
        result["positive_folds_oa_descriptive"] = sum(row["delta_oa"] > 0 for row in matching_folds)
        result["total_folds_descriptive"] = len(matching_folds)
        summary_rows.append(result)
    variance_rows = []
    for backbone, scene, fold, family in sorted({(row["backbone"], row["scene"], row["fold"], row["family"]) for row in aggregate_pairs if row["domain"] == "controlled"}):
        items = [row for row in aggregate_pairs if row["backbone"] == backbone and row["scene"] == scene and row["fold"] == fold and row["family"] == family and row["domain"] == "controlled"]
        model_means = [_mean(row["delta_oa"] for row in items if row["model_seed"] == seed) for seed in sorted({row["model_seed"] for row in items})]
        mask_means = [_mean(row["delta_oa"] for row in items if row["mask_seed"] == seed) for seed in sorted({row["mask_seed"] for row in items})]
        variance_rows.append({
            "backbone": backbone,
            "scene": scene,
            "fold": fold,
            "family": family,
            "model_seed_sd_pp": statistics.pstdev(model_means) * 100,
            "mask_seed_sd_pp": statistics.pstdev(mask_means) * 100,
            "total_grid_sd_pp": statistics.pstdev([row["delta_oa"] for row in items]) * 100,
        })
    _csv(OUT / "metrics_raw.csv", scalar_rows)
    _csv(OUT / "per_class_accuracy.csv", per_class_rows)
    _write_new_json(OUT / "confusion_matrices.json", confusion)
    _csv(OUT / "paired_metrics.csv", pairs)
    _csv(OUT / "aggregate_pair_grid.csv", aggregate_pairs)
    _csv(OUT / "fold_summary.csv", folds)
    _csv(OUT / "scene_summary.csv", scenes)
    _csv(OUT / "scene_cluster_summary.csv", summary_rows)
    _csv(OUT / "variance_components.csv", variance_rows)
    _csv(OUT / "clean_equivalence_audit.csv", audits)
    lines = [
        "# Fixed-mask-seed and complete-metric audit",
        "",
        "All 54 frozen model instances passed exact clean equivalence. Controlled masks were shared across model initializations. Folds are descriptive because their test centers overlap; the confidence intervals below resample the three scenes.",
        "",
        "| Backbone | Family | B0 OA | CMA OA | ΔOA (pp) | Scene-cluster 95% CI (pp) | Positive scenes | Positive folds (descriptive) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['backbone']} | {row['family']} | {100*row['b0_oa']:.2f} | {100*row['cma_oa']:.2f} | {100*row['delta_oa']:+.2f} | [{100*row['delta_oa_ci95_low']:+.2f}, {100*row['delta_oa_ci95_high']:+.2f}] | {row['positive_scenes_oa']}/{row['independent_scenes']} | {row['positive_folds_oa_descriptive']}/{row['total_folds_descriptive']} |"
        )
    lines.extend(["", "AA, Macro-F1, Kappa, per-class accuracy, and confusion matrices are archived in the companion CSV/JSON files.", ""])
    _write_new(OUT / "summary.md", "\n".join(lines))
    _write_new_json(OUT / "evaluation_complete.json", {"status": "COMPLETE", "manifest_file_sha256": _sha256(MANIFEST), "units": counts, "exact_clean_equivalence": "54/54 PASS", "created_utc": datetime.now(timezone.utc).isoformat()})
    print(json.dumps({"status": "COMPLETE", "units": counts, "summary": str(OUT / "summary.md")}, indent=2))


def preflight() -> None:
    inventory = _source_inventory()
    center = final._center_sources()
    spectral = final._sf_sources()
    if len(center) != 27 or len(spectral) != 27:
        raise ValueError("Expected 27 frozen units per backbone")
    print(json.dumps({
        "status": "PREFLIGHT_PASS_NO_NEW_TEST_METRICS",
        "center_units": len(center),
        "spectralformer_units": len(spectral),
        "mask_seeds": _fixed_mask_seeds(),
        "final_manifest_sha256": inventory["final_confirmation_manifest"]["sha256"],
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--preflight", action="store_true")
    actions.add_argument("--seal", action="store_true")
    actions.add_argument("--evaluate", choices=("centermamba", "spectralformer", "all"))
    actions.add_argument("--aggregate", action="store_true")
    parser.add_argument("--max-units", type=int, default=None)
    args = parser.parse_args()
    if args.max_units is not None and args.max_units < 1:
        parser.error("--max-units must be positive")
    if args.preflight:
        preflight()
    elif args.seal:
        seal()
    elif args.evaluate:
        evaluate(args.evaluate, args.max_units)
    else:
        aggregate()


if __name__ == "__main__":
    main()
