"""One-time matched B0/CMA test evaluation under a sealed SpectralFormer protocol.

Training artifacts are immutable inputs. The evaluator refuses to run unless
both the test matrix and the evaluator-source preflight are sealed, and it
never overwrites a completed per-pair result.
"""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml


PROJECT_ROOT = workspace_root()
sys.path.insert(0, str(resolve_asset_path(PROJECT_ROOT / "src")))

from lambda_mamba.data.corruptions import FixedGridSpectralCorruptionDataset  # noqa: E402
from lambda_mamba.data.envi_dataset import (  # noqa: E402
    EnviScene,
    HyperspectralPatchDataset,
    collate_hyperspectral,
    compute_band_statistics,
)
from lambda_mamba.models.conditional_missingness_adapter import ConditionalMissingnessAdapter  # noqa: E402
from lambda_mamba.models.spectralformer_adapter import SpectralFormerAdapter  # noqa: E402


ARCHITECTURE = {
    "mode": "CAF", "dim": 64, "depth": 5, "heads": 4, "mlp_dim": 8,
    "near_band": 3, "dropout": 0.1, "emb_dropout": 0.1,
}
SCENE_CONFIGS = {
    "hanchuan": "configs/dataset/whu_hi_hanchuan.yaml",
    "honghu": "configs/dataset/whu_hi_honghu.yaml",
    "salinas": "configs/dataset/salinas_aviris.yaml",
}
EVALUATOR_SOURCE_PATHS = {
    "evaluator": "scripts/evaluate_spectralformer_cma_test.py",
    "spectralformer_wrapper": "src/lambda_mamba/models/spectralformer_adapter.py",
    "conditional_adapter": "src/lambda_mamba/models/conditional_missingness_adapter.py",
    "envi_dataset": "src/lambda_mamba/data/envi_dataset.py",
    "corruptions": "src/lambda_mamba/data/corruptions.py",
    "official_vit": "third_party/IEEE_TGRS_SpectralFormer-main/vit_pytorch.py",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite test artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_scene(config_relative: str) -> tuple[dict[str, Any], EnviScene]:
    config = yaml.safe_load((resolve_asset_path(PROJECT_ROOT / config_relative)).read_text(encoding="utf-8"))
    root = resolve_asset_path(PROJECT_ROOT / config["directory"])
    scene = EnviScene.open(
        root / config["cube_header"], root / config["cube_file"],
        root / config["label_header"], root / config["label_file"],
        scene_id=str(config["scene_id"]), sensor_id=str(config["sensor_id"]),
    )
    return config, scene


def _load_train_test_split(path: Path, expected_digest: str) -> dict[str, np.ndarray]:
    """The protocol is sealed; this is the first function permitted to read test coordinates."""
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata_json"]))
        if metadata.get("sha256") != expected_digest:
            raise ValueError(f"Split digest mismatch for {path}")
        return {name: np.asarray(archive[name], dtype=np.int64).copy() for name in ("train", "test")}


def _loader(dataset) -> DataLoader:
    return DataLoader(
        dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=True,
        drop_last=False, collate_fn=collate_hyperspectral,
    )


def _build_backbone(scene: EnviScene, config: dict[str, Any]) -> SpectralFormerAdapter:
    return SpectralFormerAdapter(
        num_bands=int(scene.cube.shape[-1]), patch_size=11,
        num_classes=int(config["num_classes"]), **ARCHITECTURE,
    )


def _metrics(truth: list[np.ndarray], prediction: list[np.ndarray], *, classes: int, loss_sum: float, samples: int) -> dict[str, Any]:
    y_true, y_pred = np.concatenate(truth), np.concatenate(prediction)
    confusion = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(confusion, (y_true, y_pred), 1)
    diagonal = np.diag(confusion).astype(np.float64)
    row = confusion.sum(axis=1).astype(np.float64)
    column = confusion.sum(axis=0).astype(np.float64)
    per_class = np.divide(diagonal, row, out=np.zeros_like(diagonal), where=row > 0)
    f1 = np.divide(2 * diagonal, row + column, out=np.zeros_like(diagonal), where=(row + column) > 0)
    oa = float(diagonal.sum() / samples)
    expected = float(np.dot(row, column) / (samples * samples))
    kappa = float((oa - expected) / (1.0 - expected)) if expected < 1.0 else 1.0
    return {
        "oa": oa, "aa": float(per_class.mean()), "macro_f1": float(f1.mean()), "kappa": kappa,
        "loss": loss_sum / samples, "samples": samples,
        "per_class_accuracy": per_class.tolist(), "confusion_matrix": confusion.tolist(),
    }


@dataclass
class _AdapterAudit:
    gate_sum: float = 0.0
    gate_sq_sum: float = 0.0
    gate_min: float = float("inf")
    gate_max: float = float("-inf")
    output_norm_sum: float = 0.0
    output_norm_max: float = 0.0
    samples: int = 0

    def update(self, diagnostics) -> None:
        gate, norm = diagnostics.gate.detach(), diagnostics.adapter_output_norm.detach()
        self.gate_sum += float(gate.sum())
        self.gate_sq_sum += float((gate * gate).sum())
        self.gate_min = min(self.gate_min, float(gate.min()))
        self.gate_max = max(self.gate_max, float(gate.max()))
        self.output_norm_sum += float(norm.sum())
        self.output_norm_max = max(self.output_norm_max, float(norm.max()))
        self.samples += int(gate.numel())

    def report(self) -> dict[str, float]:
        mean = self.gate_sum / self.samples
        variance = max(0.0, self.gate_sq_sum / self.samples - mean * mean)
        return {
            "gate_mean": mean, "gate_std": variance ** 0.5, "gate_min": self.gate_min,
            "gate_max": self.gate_max, "adapter_output_norm_mean": self.output_norm_sum / self.samples,
            "adapter_output_norm_max": self.output_norm_max,
        }


@torch.no_grad()
def _evaluate_pair(
    model: ConditionalMissingnessAdapter, dataset, *, device: torch.device, classes: int, clean: bool
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    model.eval()
    b0_truth: list[np.ndarray] = []
    b0_pred: list[np.ndarray] = []
    cma_truth: list[np.ndarray] = []
    cma_pred: list[np.ndarray] = []
    b0_loss = cma_loss = 0.0
    samples = mismatches = 0
    diff_sum = diff_count = 0
    diff_max = 0.0
    diagnostics = _AdapterAudit()
    for batch in _loader(dataset):
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        wavelength = batch["wavelength_nm"].to(device, non_blocking=True)
        mask = batch["band_valid_mask"].to(device, non_blocking=True)
        b0_logits = model.backbone(x)
        cma_logits, detail = model(x, mask, wavelength, return_diagnostics=True)
        b0_loss += float(torch.nn.functional.cross_entropy(b0_logits, y, reduction="sum"))
        cma_loss += float(torch.nn.functional.cross_entropy(cma_logits, y, reduction="sum"))
        b0_truth.append(y.cpu().numpy())
        cma_truth.append(y.cpu().numpy())
        b0_pred.append(b0_logits.argmax(dim=1).cpu().numpy())
        cma_pred.append(cma_logits.argmax(dim=1).cpu().numpy())
        diagnostics.update(detail)
        if clean:
            difference = (b0_logits - cma_logits).abs()
            mismatches += int((b0_logits.argmax(dim=1) != cma_logits.argmax(dim=1)).sum())
            diff_sum += float(difference.sum())
            diff_count += int(difference.numel())
            diff_max = max(diff_max, float(difference.max()))
        samples += int(y.numel())
    b0 = _metrics(b0_truth, b0_pred, classes=classes, loss_sum=b0_loss, samples=samples)
    cma = _metrics(cma_truth, cma_pred, classes=classes, loss_sum=cma_loss, samples=samples)
    equivalence = None
    if clean:
        equivalence = {
            "status": "PASS" if mismatches == 0 and diff_max <= 1e-6 and diagnostics.gate_max == 0.0 and diagnostics.output_norm_max == 0.0 else "FAIL",
            "samples": samples, "prediction_mismatches": mismatches,
            "prediction_mismatch_rate": mismatches / samples,
            "max_abs_logit_diff": diff_max, "mean_abs_logit_diff": diff_sum / diff_count,
            "gate_max": diagnostics.gate_max, "adapter_output_norm_max": diagnostics.output_norm_max,
        }
        if b0 != cma:
            raise RuntimeError("Clean B0 and CMA metrics differ despite exact-equivalence claim")
    cma["adapter_diagnostics"] = diagnostics.report()
    return b0, cma, equivalence


def _summaries(evaluations: dict[str, dict[str, dict[str, Any]]]) -> tuple[dict[str, Any], dict[str, float]]:
    result = {}
    for group in ("B0", "CMA"):
        conditions = evaluations[group]
        result[group] = {
            "clean_oa": conditions["clean"]["oa"], "clean_aa": conditions["clean"]["aa"],
            "clean_macro_f1": conditions["clean"]["macro_f1"], "clean_kappa": conditions["clean"]["kappa"],
            "random30_oa": conditions["random_drop_30"]["oa"],
            "contiguous20_oa": conditions["contiguous_drop_20"]["oa"],
            "seen_mean_oa": (conditions["random_drop_30"]["oa"] + conditions["contiguous_drop_20"]["oa"]) / 2,
            "unseen_mean_oa": sum(conditions[name]["oa"] for name in ("random_drop_10", "random_drop_50", "contiguous_drop_10", "contiguous_drop_30")) / 4,
        }
    deltas = {f"delta_{name}": result["CMA"][name] - result["B0"][name] for name in result["B0"]}
    return result, deltas


def _sealed_record(manifest: dict[str, Any], scene_key: str, fold: int, seed: int) -> dict[str, Any]:
    for record in manifest["records"]:
        if (record["scene_key"], record["fold"], record["initialization_seed"]) == (scene_key, fold, seed):
            return record
    raise ValueError(f"Missing sealed evaluation record for {(scene_key, fold, seed)}")


def _validate_evaluator_preflight(report_dir: Path, test_manifest: Path) -> dict[str, Any]:
    path = report_dir / "spectralformer_test_evaluator_preflight.json"
    document = _read_json(path)
    if document.get("status") != "SEALED_BEFORE_TEST_EVALUATION":
        raise ValueError(f"Evaluator preflight is not sealed: {path}")
    if document.get("test_manifest_sha256") != _sha256(test_manifest):
        raise ValueError("Test matrix changed after evaluator preflight")
    actual = {name: _sha256(resolve_asset_path(PROJECT_ROOT / relative)) for name, relative in EVALUATOR_SOURCE_PATHS.items()}
    if document.get("source_sha256") != actual:
        raise ValueError("Evaluator or its required implementation sources changed after preflight")
    return document


def _result_path(run_root: Path, scene_key: str, fold: int, seed: int) -> Path:
    return run_root / scene_key / f"fold_{fold}" / f"init_{seed}" / "test_result.json"


def _run_one(
    *, manifest: dict[str, Any], manifest_sha256: str, scene_key: str, fold: int, seed: int,
    run_root: Path, device: torch.device,
) -> dict[str, Any]:
    sealed = _sealed_record(manifest, scene_key, fold, seed)
    result_path = _result_path(run_root, scene_key, fold, seed)
    if result_path.exists():
        existing = _read_json(result_path)
        if existing.get("test_evaluation_manifest_sha256") != manifest_sha256:
            raise ValueError(f"Existing test result uses a different manifest: {result_path}")
        print(json.dumps({"status": "RESUME_COMPLETE", "scene": scene_key, "fold": fold, "init_seed": seed}), flush=True)
        return existing
    if result_path.parent.exists():
        raise FileExistsError(f"Refusing to alter incomplete/existing test directory: {result_path.parent}")
    for path_key, hash_key in (("b0_checkpoint_path", "b0_checkpoint_sha256"), ("cma_checkpoint_path", "cma_checkpoint_sha256")):
        target = resolve_asset_path(PROJECT_ROOT / sealed[path_key])
        if _sha256(target) != sealed[hash_key]:
            raise ValueError(f"Checkpoint changed after test-evaluation seal: {target}")
    config, scene = _load_scene(SCENE_CONFIGS[scene_key])
    split = _load_train_test_split(resolve_asset_path(PROJECT_ROOT / sealed["split_path"]), sealed["split_sha256"])
    mean, std = compute_band_statistics(scene.cube, split["train"])
    test = HyperspectralPatchDataset(
        scene, split["test"], patch_size=11, band_mean=mean, band_std=std,
        split_id=f"spectralformer-test:{scene_key}:fold-{fold}:init-{seed}:test",
    )
    backbone = _build_backbone(scene, config)
    b0_payload = torch.load(resolve_asset_path(PROJECT_ROOT / sealed["b0_checkpoint_path"]), map_location="cpu")
    if b0_payload.get("split_sha256") != sealed["split_sha256"] or b0_payload.get("step") != 400:
        raise ValueError("B0 checkpoint metadata mismatch")
    backbone.load_state_dict(b0_payload["model"], strict=True)
    model = ConditionalMissingnessAdapter(backbone, feature_dim=64, bottleneck_dim=16, include_wavelength=True).to(device)
    cma_payload = torch.load(resolve_asset_path(PROJECT_ROOT / sealed["cma_checkpoint_path"]), map_location="cpu")
    if cma_payload.get("split_sha256") != sealed["split_sha256"] or cma_payload.get("b0_checkpoint_sha256") != sealed["b0_checkpoint_sha256"]:
        raise ValueError("CMA checkpoint pairing metadata mismatch")
    model.adapter.load_state_dict(cma_payload["adapter_state_dict"], strict=True)
    model.gate.load_state_dict(cma_payload["gate_state_dict"], strict=True)

    datasets: dict[str, Any] = {"clean": test}
    for condition in manifest["conditions"]:
        if condition["name"] != "clean":
            datasets[condition["name"]] = FixedGridSpectralCorruptionDataset(
                test, corruption=condition["type"], severity=float(condition["severity"]), seed=seed
            )
    evaluations = {"B0": {}, "CMA": {}}
    clean_equivalence = None
    for condition in manifest["conditions"]:
        name = condition["name"]
        print(json.dumps({"status": "EVALUATE", "scene": scene.scene_id, "fold": fold, "init_seed": seed, "condition": name}), flush=True)
        b0_metrics, cma_metrics, equivalence = _evaluate_pair(
            model, datasets[name], device=device, classes=int(config["num_classes"]), clean=name == "clean"
        )
        evaluations["B0"][name] = b0_metrics
        evaluations["CMA"][name] = cma_metrics
        if equivalence is not None:
            clean_equivalence = equivalence
        print(json.dumps({"status": "CONDITION_COMPLETE", "scene": scene.scene_id, "fold": fold, "init_seed": seed, "condition": name, "b0_oa": b0_metrics["oa"], "cma_oa": cma_metrics["oa"]}), flush=True)
    if clean_equivalence is None or clean_equivalence["status"] != "PASS":
        raise RuntimeError("Test clean-equivalence failure; refusing to save a non-clean-safe result")
    summary, deltas = _summaries(evaluations)
    result = {
        "status": "COMPLETE_TEST_EVALUATION", "protocol": manifest["protocol"], "test_metrics_used": True,
        "test_evaluation_manifest_sha256": manifest_sha256, "scene": scene.scene_id, "scene_key": scene_key,
        "fold": fold, "initialization_seed": seed, "split_sha256": sealed["split_sha256"],
        "test_samples": int(len(test)), "b0_checkpoint_path": sealed["b0_checkpoint_path"],
        "b0_checkpoint_sha256": sealed["b0_checkpoint_sha256"], "cma_checkpoint_path": sealed["cma_checkpoint_path"],
        "cma_checkpoint_sha256": sealed["cma_checkpoint_sha256"], "clean_equivalence": clean_equivalence,
        "evaluations": evaluations, "summary": summary, "deltas": deltas,
    }
    _write_json_new(result_path, result)
    print(json.dumps({"status": "COMPLETE_RUN", "scene": scene.scene_id, "fold": fold, "init_seed": seed, "seen_delta": deltas["delta_seen_mean_oa"], "unseen_delta": deltas["delta_unseen_mean_oa"]}), flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=tuple(SCENE_CONFIGS), required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--init-seeds", type=int, nargs="+", default=[20260911, 20260912, 20260913])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run-root", type=Path, default=resolve_asset_path("runs/cross_backbone/spectralformer_test_evaluation"))
    args = parser.parse_args()
    folds, seeds = sorted(set(args.folds)), sorted(set(args.init_seeds))
    if not folds or any(fold not in {1, 2, 3} for fold in folds):
        parser.error("--folds must be a non-empty subset of 1 2 3")
    if not seeds or any(seed not in {20260911, 20260912, 20260913} for seed in seeds):
        parser.error("--init-seeds must be a non-empty subset of the three preregistered seeds")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    report_dir = resolve_asset_path(PROJECT_ROOT / "reports/cross_backbone")
    manifest_path = report_dir / "spectralformer_test_evaluation_manifest.json"
    manifest = _read_json(manifest_path)
    if manifest.get("status") != "SEALED_BEFORE_TEST_EVALUATION":
        raise ValueError("Test evaluation matrix is not sealed")
    _validate_evaluator_preflight(report_dir, manifest_path)
    run_root = args.run_root if args.run_root.is_absolute() else resolve_asset_path(PROJECT_ROOT / args.run_root)
    print(json.dumps({"status": "STARTED_TEST_EVALUATION", "scene": args.scene, "folds": folds, "init_seeds": seeds, "runs": len(folds) * len(seeds), "manifest_sha256": _sha256(manifest_path)}), flush=True)
    for fold in folds:
        for seed in seeds:
            _run_one(manifest=manifest, manifest_sha256=_sha256(manifest_path), scene_key=args.scene, fold=fold, seed=seed, run_root=run_root, device=device)
    print(json.dumps({"status": "COMPLETE_SCENE_TEST_EVALUATION", "scene": args.scene}), flush=True)


if __name__ == "__main__":
    main()
