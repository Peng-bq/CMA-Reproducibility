"""Pre-registered CenterMamba gate-decomposition training.

This runner never constructs a test dataset.  It trains the three missing
mechanism controls for the sequence

    1 -> 1[q > 0] -> q -> q * sigmoid(a_phi(d_m)).

The final CMA arm is reused rather than retrained.  Test inference is handled
by ``evaluate_gate_decomposition_ablation.py`` only after all new checkpoints
have been sealed.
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
from lambda_mamba.data.splits import load_split
from lambda_mamba.models.gate_decomposition_adapter import GateDecompositionAdapter
from run_conditional_missingness_adapter import load_legacy_checkpoint, make_datasets
from run_phase10_sensor_response import (
    PROJECT_ROOT,
    load_yaml,
    make_loader,
    move_view,
    seed_everything,
)


PROTOCOL_VERSION = "cma_gate_decomposition_v1"
ROOT = resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/gate_decomposition_v1")
MANIFEST = resolve_asset_path(ROOT / "gate_decomposition_training_manifest.json")
STEP = 4800
VARIANTS = ("ungated", "binary", "q_only")
GATE_RULES = {
    "ungated": "1",
    "binary": "I[q>0]",
    "q_only": "q (q=0 on a complete spectrum)",
    "cma": "I[q>0] q sigmoid(a_phi(d_m))",
}
EXPECTED_NOMINAL_PARAMS = 2417
EXPECTED_EFFECTIVE_PARAMS = {"ungated": 2256, "binary": 2256, "q_only": 2256}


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


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_new_json(path: Path, payload: Any) -> None:
    _write_new(path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _write_state(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _unit_id(source: dict[str, Any]) -> str:
    key = source["key"]
    return f"{key['scene']}__{key['fold']}__init_{key['initialization']}"


def _unit_dir(variant: str, source: dict[str, Any]) -> Path:
    key = source["key"]
    return resolve_asset_path(ROOT / "runs") / variant / str(key["scene"]) / str(key["fold"]) / f"init_{key['initialization']}"


def _checkpoint_path(variant: str, source: dict[str, Any]) -> Path:
    return _unit_dir(variant, source) / f"gate_{variant}_mask_only_{STEP}.pt"


def _state_path(variant: str) -> Path:
    return resolve_asset_path(ROOT / f"training_state_{variant}.json")


def _dependency_paths() -> dict[str, Path]:
    return {
        "runner": Path(__file__).resolve(),
        "gate_adapter": resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/models/gate_decomposition_adapter.py"),
        "base_adapter": resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/models/conditional_missingness_adapter.py"),
        "source_inventory": resolve_asset_path(PROJECT_ROOT / "scripts/run_final_model_confirmation_training.py"),
        "training_data_builder": resolve_asset_path(PROJECT_ROOT / "scripts/run_conditional_missingness_adapter.py"),
    }


def _fixed_evaluation_sources() -> dict[str, Any]:
    fixed = resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/fixed_mask_seed_evaluation_v1/fixed_mask_seed_protocol_manifest.json")
    realistic = resolve_asset_path(PROJECT_ROOT / "final_evidence/realistic_degradation/realistic_degradation_protocol_manifest.json")
    if not fixed.is_file() or not realistic.is_file():
        raise FileNotFoundError("The frozen fixed-mask or realistic-degradation protocol is missing")
    realistic_payload = _read(realistic)
    required_realistic_hash = "05e01ba29525f5f0d690a42123bfe4ca9ffa82604b988f92816ec028a3d364bc"
    if realistic_payload.get("manifest_sha256") != required_realistic_hash:
        raise ValueError("Realistic-degradation semantic hash drift")
    return {
        "fixed_mask_protocol": {
            "path": str(fixed.relative_to(PROJECT_ROOT)),
            "file_sha256": _sha256(fixed),
        },
        "realistic_protocol": {
            "path": str(realistic.relative_to(PROJECT_ROOT)),
            "file_sha256": _sha256(realistic),
            "semantic_sha256": required_realistic_hash,
        },
    }


def _manifest_payload(sources: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "status": "SEALED_BEFORE_GATE_DECOMPOSITION_TRAINING",
        "protocol_version": PROTOCOL_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "separate exact exclusion, severity scaling, and learned modulation without changing the frozen CenterMamba sources",
        "matrix": {
            "scenes": ["hanchuan", "honghu", "salinas"],
            "spatial_folds_per_scene": 3,
            "initializations_per_fold": 3,
            "units_per_variant": 27,
            "new_variants": list(VARIANTS),
            "reused_variant": "cma",
        },
        "gate_rules": GATE_RULES,
        "controlled_variables": {
            "backbone": "frozen Legacy CenterMamba B0",
            "descriptor": "Mask-only 8-slot descriptor; four wavelength slots fixed to zero",
            "bottleneck_dim": 16,
            "nominal_module_parameters": EXPECTED_NOMINAL_PARAMS,
            "effective_parameters": {**EXPECTED_EFFECTIVE_PARAMS, "cma": EXPECTED_NOMINAL_PARAMS},
            "adaptation_steps": STEP,
            "optimizer": "same scene/fold source AdamW hyperparameters as frozen CMA-v1",
            "training_mixture": {"clean": 0.85, "random_drop_30": 0.075, "contiguous_drop_20": 0.075},
            "preprocessing_splits_masks": "unchanged",
        },
        "interpretation_boundary": {
            "ordinary_existing_result": "learned-only sigmoid(a_phi(d_m)); retained as an extra control and not relabeled as g=1",
            "new_ungated_result": "the only row that may be called g=1",
            "no_test_tuning": True,
        },
        "test_access": {"test_dataset_constructed": False, "test_metrics_opened": False},
        "sources": [original._center_source_manifest(source) for source in sources],
        "evaluation_sources": _fixed_evaluation_sources(),
        "code_sha256": {
            name: {"path": str(path.relative_to(PROJECT_ROOT)), "sha256": _sha256(path)}
            for name, path in _dependency_paths().items()
        },
    }


def initialize() -> None:
    if ROOT.exists():
        raise FileExistsError(f"Gate-decomposition directory already exists: {ROOT}")
    sources = original._center_sources()
    if len(sources) != 27:
        raise ValueError(f"Expected 27 CenterMamba sources, found {len(sources)}")
    ROOT.mkdir(parents=True, exist_ok=False)
    payload = _manifest_payload(sources)
    payload["semantic_sha256"] = _canonical(payload)
    _write_new_json(MANIFEST, payload)
    _write_new(
        resolve_asset_path(ROOT / "gate_decomposition_training_manifest.md"),
        "\n".join(
            [
                "# CenterMamba gate-decomposition training seal",
                "",
                f"- Protocol: `{PROTOCOL_VERSION}`",
                f"- Semantic SHA-256: `{payload['semantic_sha256']}`",
                "- New arms: `g=1`, `g=I[q>0]`, and `g=q`.",
                "- Reused arm: frozen Mask-only CMA, `g=I[q>0] q sigmoid(a_phi(d_m))`.",
                "- Existing ordinary-adapter evidence is learned-only and is not relabeled as `g=1`.",
                "- No test dataset or metric is opened during training.",
                "",
            ]
        ),
    )
    for variant in VARIANTS:
        _write_new_json(
            _state_path(variant),
            {
                "status": "READY_FOR_TRAINING",
                "protocol_semantic_sha256": payload["semantic_sha256"],
                "variant": variant,
                "completed_units": [],
                "test_metrics_used": False,
            },
        )
    print(
        json.dumps(
            {
                "status": "SEALED_READY_FOR_GATE_DECOMPOSITION_TRAINING",
                "protocol_semantic_sha256": payload["semantic_sha256"],
                "new_variants": VARIANTS,
                "units_per_variant": 27,
                "test_metrics_used": False,
            },
            indent=2,
        )
    )


def _load_manifest() -> dict[str, Any]:
    payload = _read(MANIFEST)
    semantic = payload.pop("semantic_sha256", None)
    if semantic != _canonical(payload):
        raise ValueError("Gate-decomposition training manifest semantic hash mismatch")
    payload["semantic_sha256"] = semantic
    if payload.get("status") != "SEALED_BEFORE_GATE_DECOMPOSITION_TRAINING":
        raise ValueError("Unexpected training-manifest status")
    if payload.get("test_access") != {"test_dataset_constructed": False, "test_metrics_opened": False}:
        raise ValueError("Training manifest crossed the no-test boundary")
    for item in payload["code_sha256"].values():
        path = resolve_asset_path(PROJECT_ROOT / item["path"])
        if _sha256(path) != item["sha256"]:
            raise ValueError(f"Code changed after protocol seal: {path}")
    for item in payload["evaluation_sources"].values():
        path = resolve_asset_path(PROJECT_ROOT / item["path"])
        if _sha256(path) != item["file_sha256"]:
            raise ValueError(f"Frozen evaluation protocol changed: {path}")
    return payload


@torch.inference_mode()
def _clean_audit(model, dataset, config: dict[str, Any], device: torch.device, seed: int, classes: int) -> dict[str, Any]:
    model.eval()
    count = mismatches = 0
    diff_sum = maximum = gate_sum = gate_max = output_sum = output_max = 0.0
    for batch in make_loader(dataset, config, shuffle=False, seed=seed):
        x, wavelength, mask, _ = move_view(batch, device)
        baseline = model.backbone(x)
        adapted, diagnostics = model(x, mask, wavelength, return_diagnostics=True)
        difference = (baseline - adapted).abs()
        count += len(x)
        mismatches += int((baseline.argmax(-1) != adapted.argmax(-1)).sum().item())
        diff_sum += float(difference.sum().item())
        maximum = max(maximum, float(difference.max().item()))
        gate_sum += float(diagnostics.gate.abs().sum().item())
        gate_max = max(gate_max, float(diagnostics.gate.abs().max().item()))
        output_sum += float(diagnostics.adapter_output_norm.sum().item())
        output_max = max(output_max, float(diagnostics.adapter_output_norm.abs().max().item()))
    return {
        "samples": count,
        "clean_prediction_mismatches": mismatches,
        "clean_prediction_mismatch_rate": mismatches / count,
        "max_clean_logit_difference": maximum,
        "mean_clean_logit_difference": diff_sum / (count * classes),
        "clean_gate_mean": gate_sum / count,
        "clean_gate_max": gate_max,
        "gated_adapter_output_norm_mean": output_sum / count,
        "gated_adapter_output_norm_max": output_max,
        "exact_equivalence": mismatches == 0 and maximum == 0.0 and gate_max == 0.0 and output_max == 0.0,
    }


def _train_one(variant: str, source: dict[str, Any], protocol_hash: str, device: torch.device) -> dict[str, Any]:
    output = _unit_dir(variant, source)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite gate-ablation unit: {output}")
    output.mkdir(parents=True, exist_ok=False)
    key = source["key"]
    seed = int(key["initialization"])
    config = load_yaml(source["config_path"])
    data = load_yaml(source["data_path"])
    classes = int(data["num_classes"])
    split, metadata = load_split(source["split_path"], expected_digest=source["split_sha256"])
    if str(metadata["sha256"]) != source["split_sha256"]:
        raise ValueError("Split digest drift")
    seed_everything(seed)
    scene, _, _, _, clean_train, training_set, _ = make_datasets(
        config, data, seed, split_override=split
    )
    backbone, b0 = load_legacy_checkpoint(
        source["clean_checkpoint"],
        in_features=scene.cube.shape[-1],
        hidden_dim=64,
        num_classes=classes,
        expected_split_sha256=source["split_sha256"],
        device=device,
    )
    if int(b0.get("step", -1)) != STEP:
        raise ValueError("B0 is not the frozen 4,800-step source")
    model = GateDecompositionAdapter(
        backbone,
        feature_dim=64,
        bottleneck_dim=16,
        include_wavelength=False,
        gate_variant=variant,
    ).to(device)
    if model.trainable_parameter_count() != EXPECTED_NOMINAL_PARAMS:
        raise ValueError("Nominal parameter schema drift")
    if model.effective_trainable_parameter_count() != EXPECTED_EFFECTIVE_PARAMS[variant]:
        raise ValueError("Effective parameter count drift")
    before = _clean_audit(model, clean_train, config, device, seed, classes)
    _write_new_json(
        output / "training_manifest.json",
        {
            "protocol_semantic_sha256": protocol_hash,
            "source": key,
            "variant": variant,
            "gate_rule": GATE_RULES[variant],
            "include_wavelength": False,
            "bottleneck_dim": 16,
            "nominal_module_parameters": EXPECTED_NOMINAL_PARAMS,
            "effective_parameters": EXPECTED_EFFECTIVE_PARAMS[variant],
            "adaptation_steps": STEP,
            "training_mixture": {"clean": 0.85, "random_drop_30": 0.075, "contiguous_drop_20": 0.075},
            "clean_audit_before_training": before,
            "test_metrics_used": False,
        },
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(config["train"]["learning_rate"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )
    iterator = iter(make_loader(training_set, config, shuffle=True, seed=seed))
    loss_sum = corrupt_sum = 0.0
    count = corrupt_count = 0
    with (output / "training_progress.jsonl").open("x", encoding="utf-8") as progress:
        for step in range(1, STEP + 1):
            model.train()
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(make_loader(training_set, config, shuffle=True, seed=seed))
                batch = next(iterator)
            x, wavelength, mask, y = move_view(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, mask, wavelength)
            individual = torch.nn.functional.cross_entropy(logits, y, reduction="none")
            loss = individual.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            loss.backward()
            optimizer.step()
            corrupt = ~mask.all(dim=1)
            loss_sum += float(individual.detach().sum().item())
            count += len(y)
            if torch.any(corrupt):
                corrupt_sum += float(individual.detach()[corrupt].sum().item())
                corrupt_count += int(corrupt.sum().item())
            if step % 100 == 0 or step == STEP:
                event = {
                    "event": "training_progress",
                    "variant": variant,
                    "source": key,
                    "step": step,
                    "target_step": STEP,
                    "train_loss_all": loss_sum / count,
                    "train_loss_corrupt": corrupt_sum / corrupt_count if corrupt_count else None,
                }
                progress.write(json.dumps(event, sort_keys=True) + "\n")
                progress.flush()
                print(json.dumps(event), flush=True)
    after = _clean_audit(model, clean_train, config, device, seed, classes)
    checkpoint = _checkpoint_path(variant, source)
    temporary = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "step": STEP,
            "split_sha256": source["split_sha256"],
            "descriptor_mode": "mask_only",
            "include_wavelength": False,
            "gate_variant": variant,
            "gate_rule": GATE_RULES[variant],
            "protocol_semantic_sha256": protocol_hash,
            "nominal_module_parameters": EXPECTED_NOMINAL_PARAMS,
            "effective_parameters": EXPECTED_EFFECTIVE_PARAMS[variant],
        },
        temporary,
    )
    temporary.replace(checkpoint)
    result = {
        "status": "COMPLETE_GATE_DECOMPOSITION_TRAINING_NO_TEST_METRICS",
        "source": key,
        "variant": variant,
        "protocol_semantic_sha256": protocol_hash,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "clean_audit_before_training": before,
        "clean_audit_after_training": after,
        "test_metrics_used": False,
    }
    _write_new_json(output / "training_complete.json", result)
    del model
    torch.cuda.empty_cache()
    return result


def preflight() -> None:
    manifest = _load_manifest()
    sources = original._center_sources()
    if [original._center_source_manifest(source) for source in sources] != manifest["sources"]:
        raise ValueError("Frozen CenterMamba source inventory drift")
    states = {}
    for variant in VARIANTS:
        state = _read(_state_path(variant))
        if state.get("protocol_semantic_sha256") != manifest["semantic_sha256"] or state.get("test_metrics_used") is not False:
            raise ValueError(f"Training state mismatch: {variant}")
        states[variant] = len(state.get("completed_units", []))
    print(
        json.dumps(
            {
                "status": "PREFLIGHT_PASS_NO_TEST_ACCESS",
                "protocol_semantic_sha256": manifest["semantic_sha256"],
                "sources": len(sources),
                "steps_per_unit": STEP,
                "completed_units": states,
            },
            indent=2,
        )
    )


def train(variant: str, max_units: int | None) -> None:
    if variant not in VARIANTS:
        raise ValueError(variant)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    manifest = _load_manifest()
    state_path = _state_path(variant)
    state = _read(state_path)
    if state.get("protocol_semantic_sha256") != manifest["semantic_sha256"] or state.get("test_metrics_used") is not False:
        raise ValueError("Training state mismatch")
    done = set(state.get("completed_units", []))
    completed_now = 0
    sources = original._center_sources()
    for index, source in enumerate(sources, 1):
        unit_id = _unit_id(source)
        if unit_id in done:
            complete = _read(_unit_dir(variant, source) / "training_complete.json")
            checkpoint = _checkpoint_path(variant, source)
            if complete.get("checkpoint_sha256") != _sha256(checkpoint):
                raise ValueError(f"Completed checkpoint hash mismatch: {checkpoint}")
            continue
        if max_units is not None and completed_now >= max_units:
            break
        print(json.dumps({"event": "unit_start", "variant": variant, "index": index, "total": 27, "unit": unit_id}), flush=True)
        complete = _train_one(variant, source, manifest["semantic_sha256"], torch.device("cuda"))
        state["completed_units"].append(unit_id)
        state["status"] = "TRAINING_IN_PROGRESS"
        _write_state(state_path, state)
        completed_now += 1
        print(json.dumps({"event": "unit_complete", "variant": variant, "index": index, "total": 27, "unit": unit_id, "checkpoint_sha256": complete["checkpoint_sha256"]}), flush=True)
    if len(state["completed_units"]) == 27:
        state["status"] = "TRAINING_COMPLETE_TEST_NOT_OPENED"
        _write_state(state_path, state)
    print(
        json.dumps(
            {
                "status": state["status"],
                "variant": variant,
                "completed_total": len(state["completed_units"]),
                "completed_now": completed_now,
                "remaining": 27 - len(state["completed_units"]),
                "test_metrics_used": False,
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--initialize", action="store_true")
    actions.add_argument("--preflight", action="store_true")
    actions.add_argument("--train", choices=VARIANTS)
    parser.add_argument("--max-units", type=int, default=None)
    args = parser.parse_args()
    if args.max_units is not None and args.max_units < 1:
        parser.error("--max-units must be positive")
    if args.initialize:
        initialize()
    elif args.preflight:
        preflight()
    else:
        train(args.train, args.max_units)


if __name__ == "__main__":
    main()
