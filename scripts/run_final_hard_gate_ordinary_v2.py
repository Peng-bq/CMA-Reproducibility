"""Recovery runner for the sealed ordinary-adapter hard-gate control.

The preceding ordinary-adapter runner stopped before its first optimizer step
because its *audit reporter* assumed a backbone ``num_classes`` attribute that
CenterMamba does not expose.  No checkpoint or test metric was produced.  This
new protocol is deliberately separate and changes only that reporter to take
the known class count from the frozen dataset metadata; the model, parameter
budget, data, split, optimization and 4,800-step schedule are identical.
"""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

import run_final_model_confirmation_training as original
from lambda_mamba.models.ordinary_conditional_adapter import OrdinaryConditionalAdapter
from run_conditional_missingness_adapter import load_legacy_checkpoint, make_datasets
from run_phase10_sensor_response import PROJECT_ROOT, load_yaml, make_loader, move_view, seed_everything
from lambda_mamba.data.splits import load_split


PROTOCOL_VERSION = "cma_hard_gate_ordinary_adapter_recovery_v1"
STEP = 4800
EXPECTED_PARAMS = 2417
ROOT = resolve_asset_path(PROJECT_ROOT / "final_model_confirmation/hard_gate_ablation/ordinary_adapter_v2")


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


def _new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _new_json(path: Path, payload: dict[str, Any]) -> None:
    _new(path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _state(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _source_id(source: dict[str, Any]) -> str:
    key = source["key"]
    return f"{key['scene']}__{key['fold']}__init_{key['initialization']}"


def _directory(source: dict[str, Any]) -> Path:
    key = source["key"]
    return resolve_asset_path(ROOT / "runs") / str(key["scene"]) / str(key["fold"]) / f"init_{key['initialization']}"


@torch.no_grad()
def _clean_audit(model: OrdinaryConditionalAdapter, dataset, config: dict[str, Any], device: torch.device, seed: int, classes: int) -> dict[str, Any]:
    model.eval()
    count = mismatch = 0
    diff_sum = maximum = gate_sum = gate_max = output_sum = output_max = 0.0
    for batch in make_loader(dataset, config, shuffle=False, seed=seed):
        x, wavelength, mask, _ = move_view(batch, device)
        baseline = model.backbone(x)
        adapted, diagnostics = model(x, mask, wavelength, return_diagnostics=True)
        diff = (baseline - adapted).abs()
        count += len(x)
        mismatch += int((baseline.argmax(dim=-1) != adapted.argmax(dim=-1)).sum().item())
        diff_sum += float(diff.sum().item())
        maximum = max(maximum, float(diff.max().item()))
        gate_sum += float(diagnostics.gate.abs().sum().item())
        gate_max = max(gate_max, float(diagnostics.gate.abs().max().item()))
        output_sum += float(diagnostics.adapter_output_norm.sum().item())
        output_max = max(output_max, float(diagnostics.adapter_output_norm.abs().max().item()))
    return {
        "samples": count, "clean_prediction_mismatches": mismatch,
        "clean_prediction_mismatch_rate": mismatch / count,
        "max_clean_logit_difference": maximum,
        "mean_clean_logit_difference": diff_sum / (count * classes),
        "clean_gate_mean": gate_sum / count, "clean_gate_max": gate_max,
        "gated_adapter_output_norm_mean": output_sum / count,
        "gated_adapter_output_norm_max": output_max,
        "exact_equivalence": mismatch == 0 and maximum == 0.0 and gate_max == 0.0 and output_max == 0.0,
    }


def _manifest(sources: list[dict[str, Any]]) -> dict[str, Any]:
    original_log = resolve_asset_path(PROJECT_ROOT / "logs/final_model_confirmation/ordinary_adapter_4800.log")
    original_runner = resolve_asset_path(PROJECT_ROOT / "scripts/run_final_model_confirmation_training.py")
    ordinary = resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/models/ordinary_conditional_adapter.py")
    return {
        "protocol_version": PROTOCOL_VERSION,
        "status": "SEALED_BEFORE_ORDINARY_ADAPTER_RECOVERY_TRAINING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "recover the hard-gate ordinary-adapter control after a pre-optimizer audit-reporting exception",
        "recovery_boundary": {
            "original_protocol": "cma_final_model_confirmation_hard_gate_v1",
            "original_log": str(original_log.relative_to(PROJECT_ROOT)),
            "original_log_sha256_at_recovery": _sha256(original_log),
            "original_state": "0/27 complete; no checkpoint; no test metric; exception before optimizer construction",
            "allowed_change": "replace unavailable backbone.num_classes audit lookup with frozen data.num_classes",
            "forbidden_change": "model, descriptor, gate, bottleneck, parameter count, split, B0 source, optimizer, learning rate, schedule, training mixture, preprocessing, test protocol",
        },
        "definition": {
            "backbone": "frozen Legacy CenterMamba B0", "classifier_frozen": True,
            "variant": "ordinary conditional adapter without CMA hard clean-safe multiplier",
            "include_wavelength": False, "descriptor_width": 8, "bottleneck_dim": 16,
            "trainable_parameters": EXPECTED_PARAMS, "adaptation_steps": STEP,
            "optimizer": "same AdamW settings from each frozen CenterMamba source config",
            "training_mixture": {"clean": .85, "random_drop_30": .075, "contiguous_drop_20": .075},
            "test_metrics_used_before_training": False,
        },
        "sources": [original._center_source_manifest(source) for source in sources],
        "code_sha256": {
            "runner": {"path": str(Path(__file__).resolve().relative_to(PROJECT_ROOT)), "sha256": _sha256(Path(__file__).resolve())},
            "ordinary_adapter": {"path": str(ordinary.relative_to(PROJECT_ROOT)), "sha256": _sha256(ordinary)},
            "original_runner": {"path": str(original_runner.relative_to(PROJECT_ROOT)), "sha256": _sha256(original_runner)},
        },
        "statistical_unit": "spatial fold after averaging three initialization seeds",
        "test_access": {"test_metrics_opened": False, "test_dataset_constructed": False},
    }


def _load_manifest() -> dict[str, Any]:
    document = _read(resolve_asset_path(ROOT / "ordinary_adapter_recovery_training_manifest.json"))
    claimed = document.pop("manifest_sha256", None)
    if claimed != _canonical(document):
        raise ValueError("Ordinary-adapter recovery manifest semantic SHA-256 mismatch")
    document["manifest_sha256"] = claimed
    if document.get("status") != "SEALED_BEFORE_ORDINARY_ADAPTER_RECOVERY_TRAINING" or document.get("test_access", {}).get("test_metrics_opened") is not False:
        raise ValueError("Unexpected recovery protocol")
    for item in document["code_sha256"].values():
        if _sha256(resolve_asset_path(PROJECT_ROOT / item["path"])) != item["sha256"]:
            raise ValueError("Code changed after recovery seal")
    return document


def _train_one(source: dict[str, Any], protocol_hash: str, device: torch.device) -> dict[str, Any]:
    output = _directory(source)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite ordinary-adapter unit: {output}")
    output.mkdir(parents=True, exist_ok=False)
    key, seed = source["key"], int(source["key"]["initialization"])
    config, data = load_yaml(source["config_path"]), load_yaml(source["data_path"])
    classes = int(data["num_classes"])
    split, metadata = load_split(source["split_path"], expected_digest=source["split_sha256"])
    if str(metadata["sha256"]) != source["split_sha256"]: raise ValueError("Split digest drift")
    seed_everything(seed)
    scene, _, _, _, clean_train, training_set, _ = make_datasets(config, data, seed, split_override=split)
    backbone, b0 = load_legacy_checkpoint(source["clean_checkpoint"], in_features=scene.cube.shape[-1], hidden_dim=64,
                                          num_classes=classes, expected_split_sha256=source["split_sha256"], device=device)
    if int(b0.get("step", -1)) != STEP: raise ValueError("B0 is not a 4,800-step frozen source")
    model = OrdinaryConditionalAdapter(backbone, feature_dim=64, bottleneck_dim=16, include_wavelength=False).to(device)
    if model.trainable_parameter_count() != EXPECTED_PARAMS: raise ValueError("Ordinary parameter budget drift")
    before = _clean_audit(model, clean_train, config, device, seed, classes)
    _new_json(output / "training_manifest.json", {"protocol_manifest_sha256": protocol_hash, "source": key,
        "variant": "ordinary_conditional_adapter", "include_wavelength": False, "bottleneck_dim": 16,
        "trainable_parameters": EXPECTED_PARAMS, "adaptation_steps": STEP,
        "training_mixture": {"clean": .85, "random_drop_30": .075, "contiguous_drop_20": .075},
        "clean_audit_before_training": before, "test_metrics_used": False})
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(config["train"]["learning_rate"]), weight_decay=float(config["train"]["weight_decay"]))
    iterator = iter(make_loader(training_set, config, shuffle=True, seed=seed))
    loss_sum = corrupt_sum = 0.0; count = corrupt_count = 0
    with (output / "training_progress.jsonl").open("x", encoding="utf-8") as log:
        for step in range(1, STEP + 1):
            model.train()
            try: batch = next(iterator)
            except StopIteration:
                iterator = iter(make_loader(training_set, config, shuffle=True, seed=seed)); batch = next(iterator)
            x, wavelength, mask, y = move_view(batch, device)
            optimizer.zero_grad(set_to_none=True); logits = model(x, mask, wavelength)
            individual = torch.nn.functional.cross_entropy(logits, y, reduction="none"); loss = individual.mean()
            if not torch.isfinite(loss): raise FloatingPointError(f"Non-finite loss at step {step}")
            loss.backward(); optimizer.step()
            corrupt = ~mask.all(dim=1); loss_sum += float(individual.detach().sum().item()); count += len(y)
            if torch.any(corrupt): corrupt_sum += float(individual.detach()[corrupt].sum().item()); corrupt_count += int(corrupt.sum().item())
            if step % 25 == 0 or step == STEP:
                event = {"event": "training_progress", "source": key, "step": step, "target_step": STEP,
                         "train_loss_all": loss_sum / count, "train_loss_corrupt": corrupt_sum / corrupt_count if corrupt_count else None,
                         "corrupt_samples": corrupt_count}
                log.write(json.dumps(event, sort_keys=True) + "\n"); log.flush(); print(json.dumps(event), flush=True)
    after = _clean_audit(model, clean_train, config, device, seed, classes)
    checkpoint = output / f"ordinary_adapter_mask_only_{STEP}.pt"; temporary = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
    torch.save({"model": model.state_dict(), "step": STEP, "split_sha256": source["split_sha256"], "descriptor_mode": "mask_only",
                "include_wavelength": False, "hard_clean_safe_gate": False, "protocol_manifest_sha256": protocol_hash,
                "trainable_parameters": EXPECTED_PARAMS}, temporary); temporary.replace(checkpoint)
    result = {"status": "COMPLETE_ORDINARY_ADAPTER_RECOVERY_TRAINING_NO_TEST_METRICS", "source": key,
              "protocol_manifest_sha256": protocol_hash, "checkpoint": str(checkpoint), "checkpoint_sha256": _sha256(checkpoint),
              "adaptation_steps": STEP, "trainable_parameters": EXPECTED_PARAMS, "clean_audit_before_training": before,
              "clean_audit_after_training": after, "test_metrics_used": False}
    _new_json(output / "training_complete.json", result); del model; torch.cuda.empty_cache(); return result


def initialize() -> None:
    if ROOT.exists(): raise FileExistsError(f"Recovery directory already exists: {ROOT}")
    sources = original._center_sources()
    ROOT.mkdir(parents=True, exist_ok=False)
    manifest = _manifest(sources); manifest["manifest_sha256"] = _canonical(manifest)
    _new_json(resolve_asset_path(ROOT / "ordinary_adapter_recovery_training_manifest.json"), manifest)
    _new(resolve_asset_path(ROOT / "ordinary_adapter_recovery_training_manifest.md"), "\n".join([
        "# Ordinary Conditional-Adapter Recovery Training Seal", "", f"Protocol: `{PROTOCOL_VERSION}`", f"Semantic SHA-256: `{manifest['manifest_sha256']}`", "",
        "The preceding runner ended before its first optimizer step because an audit-reporting attribute lookup was unavailable in CenterMamba.",
        "This recovery changes only the audit denominator lookup to the frozen dataset class count. It preserves the ordinary-adapter model, Mask-only descriptor, 2,417 trainable parameters, B0 sources, 4,800 steps, optimizer settings and 85/7.5/7.5 mixture.",
        "No test dataset or metric is read during recovery training.", ""]))
    _new_json(resolve_asset_path(ROOT / "training_state.json"), {"protocol_manifest_sha256": manifest["manifest_sha256"], "test_metrics_used": False, "completed_units": [], "status": "READY_FOR_ORDINARY_ADAPTER_RECOVERY_TRAINING"})
    print(json.dumps({"status": "SEALED_READY_FOR_RECOVERY_TRAINING", "protocol_sha256": manifest["manifest_sha256"], "units": 27, "test_metrics_used": False}, indent=2))


def train() -> None:
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required")
    manifest, state_path = _load_manifest(), resolve_asset_path(ROOT / "training_state.json"); state = _read(state_path)
    if state.get("protocol_manifest_sha256") != manifest["manifest_sha256"] or state.get("test_metrics_used") is not False: raise ValueError("Recovery state mismatch")
    done = {(str(x["scene"]), str(x["fold"]), int(x["initialization"])) for x in state["completed_units"]}
    for index, source in enumerate(original._center_sources(), 1):
        key = source["key"]; triple = (str(key["scene"]), str(key["fold"]), int(key["initialization"]))
        output = _directory(source)
        if triple in done:
            complete = _read(output / "training_complete.json")
            if complete.get("checkpoint_sha256") != _sha256(resolve_asset_path(complete["checkpoint"])): raise ValueError("Completed recovery checkpoint hash mismatch")
            continue
        if output.exists(): raise FileExistsError(f"Refusing to alter incomplete recovery unit: {output}")
        print(json.dumps({"event": "unit_start", "index": index, "total": 27, **key}), flush=True)
        complete = _train_one(source, manifest["manifest_sha256"], torch.device("cuda"))
        state["completed_units"].append({"scene": key["scene"], "fold": key["fold"], "initialization": key["initialization"], "checkpoint_sha256": complete["checkpoint_sha256"]})
        state["status"] = "ORDINARY_ADAPTER_RECOVERY_TRAINING_IN_PROGRESS"; _state(state_path, state)
        print(json.dumps({"event": "unit_complete", "index": index, "total": 27, **key}), flush=True)
    if len(state["completed_units"]) != 27: raise RuntimeError("Recovery matrix incomplete")
    state["status"] = "ORDINARY_ADAPTER_RECOVERY_TRAINING_COMPLETE_TEST_NOT_OPENED"; _state(state_path, state)
    print(json.dumps({"status": state["status"], "units": 27, "test_metrics_used": False}, indent=2))


def preflight() -> None:
    manifest = _load_manifest(); sources = original._center_sources()
    if [original._center_source_manifest(s) for s in sources] != manifest["sources"]: raise ValueError("Frozen source set drifted")
    state = _read(resolve_asset_path(ROOT / "training_state.json"))
    if state.get("protocol_manifest_sha256") != manifest["manifest_sha256"] or state.get("test_metrics_used") is not False: raise ValueError("State mismatch")
    print(json.dumps({"status": "PREFLIGHT_PASS_NO_TEST_ACCESS", "protocol_sha256": manifest["manifest_sha256"], "units": len(sources), "steps": STEP, "parameters": EXPECTED_PARAMS}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--initialize", action="store_true"); parser.add_argument("--preflight-only", action="store_true"); parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if sum((args.initialize, args.preflight_only, args.train)) != 1: parser.error("Choose exactly one action")
    if args.initialize: initialize()
    elif args.preflight_only: preflight()
    else: train()


if __name__ == "__main__": main()
