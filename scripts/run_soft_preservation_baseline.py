"""Seal and train the CMA soft-preservation mechanism control.

The control uses the same frozen CenterMamba B0 source, Mask-only descriptor,
ordinary residual adapter, 2,417 trainable parameters, 4,800 updates, and
85/7.5/7.5 training mixture as the final hard-gated CMA experiment.  The hard
zero-preservation multiplier is removed.  On clean samples only, a fixed
temperature-scaled KL term encourages the adapted predictions to match the
frozen B0 predictions.  No test dataset or test metric is read by this file.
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
import torch.nn.functional as F

import run_final_model_confirmation_training as original
from lambda_mamba.data.splits import load_split
from lambda_mamba.models.ordinary_conditional_adapter import OrdinaryConditionalAdapter
from run_conditional_missingness_adapter import load_legacy_checkpoint, make_datasets
from run_phase10_sensor_response import (
    PROJECT_ROOT,
    load_yaml,
    make_loader,
    move_view,
    seed_everything,
)


PROTOCOL_VERSION = "cma_soft_preservation_kl_v1"
STEP = 4800
EXPECTED_PARAMS = 2417
TEMPERATURE = 2.0
DISTILLATION_WEIGHT = 1.0
ROOT = resolve_asset_path(PROJECT_ROOT / "soft_preservation_baseline")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode()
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
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _source_id(source: dict[str, Any]) -> str:
    key = source["key"]
    return f"{key['scene']}__{key['fold']}__init_{key['initialization']}"


def _unit_dir(source: dict[str, Any]) -> Path:
    key = source["key"]
    return resolve_asset_path(ROOT / "runs") / str(key["scene"]) / str(key["fold"]) / f"init_{key['initialization']}"


def _state_path(shard_index: int, num_shards: int) -> Path:
    return resolve_asset_path(ROOT / f"training_state_shard_{shard_index}_of_{num_shards}.json")


@torch.no_grad()
def _clean_audit(
    model: OrdinaryConditionalAdapter,
    dataset,
    config: dict[str, Any],
    device: torch.device,
    seed: int,
    classes: int,
) -> dict[str, Any]:
    model.eval()
    count = mismatches = 0
    diff_sum = maximum = gate_sum = gate_max = output_sum = output_max = 0.0
    for batch in make_loader(dataset, config, shuffle=False, seed=seed):
        x, wavelength, mask, _ = move_view(batch, device)
        baseline = model.backbone(x)
        adapted, diagnostics = model(x, mask, wavelength, return_diagnostics=True)
        difference = (baseline - adapted).abs()
        count += len(x)
        mismatches += int((baseline.argmax(dim=-1) != adapted.argmax(dim=-1)).sum().item())
        diff_sum += float(difference.sum().item())
        maximum = max(maximum, float(difference.max().item()))
        gate_sum += float(diagnostics.gate.abs().sum().item())
        gate_max = max(gate_max, float(diagnostics.gate.abs().max().item()))
        output_sum += float(diagnostics.adapter_output_norm.sum().item())
        output_max = max(output_max, float(diagnostics.adapter_output_norm.max().item()))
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
        "exact_equivalence": mismatches == 0 and maximum == 0.0,
    }


def _sealed_source_manifests(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Hash the complete source matrix once, caching repeated file paths."""
    names = (
        "screen_path", "run_config_path", "config_path", "data_path", "split_path",
        "clean_checkpoint", "mixed_checkpoint", "adapter_checkpoint",
    )
    cache: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    for index, source in enumerate(sources, 1):
        files: dict[str, dict[str, str]] = {}
        for name in names:
            path = resolve_asset_path(source[name])
            canonical = str(path.resolve())
            if canonical not in cache:
                cache[canonical] = _sha256(path)
            files[name] = {"path": str(path), "sha256": cache[canonical]}
        records.append({**source["key"], "split_sha256": source["split_sha256"], "files": files})
        print(json.dumps({"event": "seal_source_hashed", "index": index,
                          "total": len(sources), "source": _source_id(source)}), flush=True)
    return records


def _manifest(sources: list[dict[str, Any]], num_shards: int) -> dict[str, Any]:
    runner = Path(__file__).resolve()
    ordinary = resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/models/ordinary_conditional_adapter.py")
    return {
        "protocol_version": PROTOCOL_VERSION,
        "status": "SEALED_BEFORE_SOFT_PRESERVATION_TRAINING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "soft logit-distillation preservation baseline for the hard clean-safe gate",
        "definition": {
            "backbone": "frozen Legacy CenterMamba B0",
            "classifier_frozen": True,
            "variant": "ordinary Mask-only conditional adapter plus clean-only KL distillation",
            "hard_clean_safe_gate": False,
            "descriptor": "mask topology only; four wavelength slots deterministically zero",
            "include_wavelength": False,
            "descriptor_width": 8,
            "bottleneck_dim": 16,
            "trainable_parameters": EXPECTED_PARAMS,
            "adaptation_steps": STEP,
            "optimizer": "same AdamW settings as each frozen CenterMamba B0 source",
            "training_mixture": {
                "clean": 0.85,
                "random_drop_30": 0.075,
                "contiguous_drop_20": 0.075,
            },
            "objective": "mean supervised cross-entropy over all samples plus clean-only temperature-scaled KL",
            "distillation_direction": "KL(B0 teacher || adapted student)",
            "distillation_temperature": TEMPERATURE,
            "distillation_weight": DISTILLATION_WEIGHT,
            "hyperparameter_selection": "fixed a priori; no test-based tuning and no lambda sweep",
        },
        "operational_shards": num_shards,
        "sources": _sealed_source_manifests(sources),
        "code_sha256": {
            "runner": {"path": str(runner.relative_to(PROJECT_ROOT)), "sha256": _sha256(runner)},
            "ordinary_adapter": {"path": str(ordinary.relative_to(PROJECT_ROOT)), "sha256": _sha256(ordinary)},
        },
        "statistical_unit": "spatial fold after averaging three initialization seeds",
        "test_access": {"test_metrics_opened": False, "test_dataset_constructed": False},
    }


def _load_manifest() -> dict[str, Any]:
    document = _read(resolve_asset_path(ROOT / "soft_preservation_training_manifest.json"))
    claimed = document.pop("manifest_sha256", None)
    if claimed != _canonical(document):
        raise ValueError("Soft-preservation manifest semantic SHA-256 mismatch")
    document["manifest_sha256"] = claimed
    if document.get("status") != "SEALED_BEFORE_SOFT_PRESERVATION_TRAINING":
        raise ValueError("Unexpected soft-preservation protocol status")
    if document.get("test_access", {}).get("test_metrics_opened") is not False:
        raise ValueError("Soft-preservation training protocol has test access")
    for item in document["code_sha256"].values():
        if _sha256(resolve_asset_path(PROJECT_ROOT / item["path"])) != item["sha256"]:
            raise ValueError(f"Code changed after protocol seal: {item['path']}")
    return document


def _sources_from_manifest(
    manifest: dict[str, Any], *, load_splits: bool = False
) -> list[dict[str, Any]]:
    """Reconstruct the training fields without rehashing the full archive.

    The complete archive is hashed when the protocol is sealed.  During
    training, ``_verify_source_files`` checks each assigned unit against those
    sealed hashes immediately before its first optimizer step.  This retains
    the same integrity boundary without rehashing all 27 units for every CLI
    action and operational shard.
    """
    sources: list[dict[str, Any]] = []
    for item in manifest["sources"]:
        files = item["files"]
        source = {
            "key": {name: item[name] for name in (
                "scene", "dataset", "scene_id", "fold", "fold_seed", "initialization"
            )},
            "split_sha256": item["split_sha256"],
            "config_path": resolve_asset_path(files["config_path"]["path"]),
            "data_path": resolve_asset_path(files["data_path"]["path"]),
            "split_path": resolve_asset_path(files["split_path"]["path"]),
            "clean_checkpoint": resolve_asset_path(files["clean_checkpoint"]["path"]),
            "mixed_checkpoint": resolve_asset_path(files["mixed_checkpoint"]["path"]),
            "adapter_checkpoint": resolve_asset_path(files["adapter_checkpoint"]["path"]),
            "_sealed_files": files,
        }
        source["data"] = load_yaml(source["data_path"])
        if load_splits:
            split, metadata = load_split(
                source["split_path"], expected_digest=source["split_sha256"]
            )
            if str(metadata["sha256"]) != source["split_sha256"]:
                raise ValueError(f"Split digest drift: {_source_id(source)}")
            source["split"] = split
        sources.append(source)
    if len(sources) != 27 or len({_source_id(source) for source in sources}) != 27:
        raise ValueError("Sealed source matrix is incomplete or duplicated")
    return sources


def _verify_source_files(source: dict[str, Any]) -> None:
    for name, item in source["_sealed_files"].items():
        path = resolve_asset_path(item["path"])
        if not path.is_file() or _sha256(path) != item["sha256"]:
            raise ValueError(f"Frozen source file changed: {_source_id(source)} / {name}")


def _train_one(source: dict[str, Any], protocol_hash: str, device: torch.device) -> dict[str, Any]:
    output = _unit_dir(source)
    if output.exists():
        raise FileExistsError(f"Refusing to alter an existing unit: {output}")
    _verify_source_files(source)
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
        raise ValueError("B0 is not a 4,800-step frozen source")
    model = OrdinaryConditionalAdapter(
        backbone, feature_dim=64, bottleneck_dim=16, include_wavelength=False
    ).to(device)
    if model.trainable_parameter_count() != EXPECTED_PARAMS:
        raise ValueError("Soft-preservation parameter budget drift")
    before = _clean_audit(model, clean_train, config, device, seed, classes)
    _new_json(
        output / "training_manifest.json",
        {
            "protocol_manifest_sha256": protocol_hash,
            "source": key,
            "variant": "soft_preservation_kl",
            "hard_clean_safe_gate": False,
            "include_wavelength": False,
            "bottleneck_dim": 16,
            "trainable_parameters": EXPECTED_PARAMS,
            "adaptation_steps": STEP,
            "distillation_temperature": TEMPERATURE,
            "distillation_weight": DISTILLATION_WEIGHT,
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
    sample_count = corrupt_count = clean_count = 0
    ce_sum = corrupt_ce_sum = distillation_sum = 0.0
    with (output / "training_progress.jsonl").open("x", encoding="utf-8") as log:
        for step in range(1, STEP + 1):
            model.train()
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(make_loader(training_set, config, shuffle=True, seed=seed))
                batch = next(iterator)
            x, wavelength, mask, labels = move_view(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, mask, wavelength)
            individual = F.cross_entropy(logits, labels, reduction="none")
            clean = mask.all(dim=1)
            corrupt = ~clean
            if torch.any(clean):
                with torch.no_grad():
                    teacher_logits = model.backbone(x[clean])
                student_log_probabilities = F.log_softmax(logits[clean] / TEMPERATURE, dim=-1)
                teacher_probabilities = F.softmax(teacher_logits / TEMPERATURE, dim=-1)
                distillation = F.kl_div(
                    student_log_probabilities,
                    teacher_probabilities,
                    reduction="batchmean",
                ) * (TEMPERATURE ** 2)
            else:
                distillation = logits.sum() * 0.0
            loss = individual.mean() + DISTILLATION_WEIGHT * distillation
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite soft-preservation loss at step {step}")
            loss.backward()
            optimizer.step()
            sample_count += len(labels)
            ce_sum += float(individual.detach().sum().item())
            if torch.any(corrupt):
                corrupt_count += int(corrupt.sum().item())
                corrupt_ce_sum += float(individual.detach()[corrupt].sum().item())
            if torch.any(clean):
                current_clean = int(clean.sum().item())
                clean_count += current_clean
                distillation_sum += float(distillation.detach().item()) * current_clean
            if step % 25 == 0 or step == STEP:
                event = {
                    "event": "training_progress",
                    "source": key,
                    "step": step,
                    "target_step": STEP,
                    "train_ce_all": ce_sum / sample_count,
                    "train_ce_corrupt": corrupt_ce_sum / corrupt_count if corrupt_count else None,
                    "train_clean_distillation": distillation_sum / clean_count if clean_count else None,
                    "clean_samples": clean_count,
                    "corrupt_samples": corrupt_count,
                }
                log.write(json.dumps(event, sort_keys=True) + "\n")
                log.flush()
                print(json.dumps(event), flush=True)
    after = _clean_audit(model, clean_train, config, device, seed, classes)
    checkpoint = output / f"soft_preservation_mask_only_{STEP}.pt"
    temporary = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "step": STEP,
            "split_sha256": source["split_sha256"],
            "descriptor_mode": "mask_only",
            "include_wavelength": False,
            "hard_clean_safe_gate": False,
            "soft_preservation": "clean_kl_distillation",
            "distillation_temperature": TEMPERATURE,
            "distillation_weight": DISTILLATION_WEIGHT,
            "protocol_manifest_sha256": protocol_hash,
            "trainable_parameters": EXPECTED_PARAMS,
        },
        temporary,
    )
    temporary.replace(checkpoint)
    complete = {
        "status": "COMPLETE_SOFT_PRESERVATION_TRAINING_NO_TEST_METRICS",
        "source": key,
        "protocol_manifest_sha256": protocol_hash,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "adaptation_steps": STEP,
        "trainable_parameters": EXPECTED_PARAMS,
        "clean_audit_before_training": before,
        "clean_audit_after_training": after,
        "test_metrics_used": False,
    }
    _new_json(output / "training_complete.json", complete)
    del model
    torch.cuda.empty_cache()
    return complete


def initialize(num_shards: int) -> None:
    if num_shards < 1:
        raise ValueError("num_shards must be positive")
    if ROOT.exists():
        raise FileExistsError(f"Protocol directory already exists: {ROOT}")
    print(json.dumps({"event": "seal_source_collection_start"}), flush=True)
    sources = original._center_sources()
    print(json.dumps({"event": "seal_source_collection_complete", "units": len(sources)}), flush=True)
    ROOT.mkdir(parents=True, exist_ok=False)
    print(json.dumps({"event": "seal_manifest_build_start"}), flush=True)
    manifest = _manifest(sources, num_shards)
    print(json.dumps({"event": "seal_manifest_build_complete"}), flush=True)
    manifest["manifest_sha256"] = _canonical(manifest)
    _new_json(resolve_asset_path(ROOT / "soft_preservation_training_manifest.json"), manifest)
    _new(
        resolve_asset_path(ROOT / "soft_preservation_training_manifest.md"),
        "\n".join(
            [
                "# CMA Soft-Preservation Baseline Training Seal",
                "",
                f"Protocol: `{PROTOCOL_VERSION}`",
                f"Semantic SHA-256: `{manifest['manifest_sha256']}`",
                "",
                "This control removes the hard clean-safe multiplier and adds a fixed clean-only KL distillation term (temperature 2, weight 1).",
                "It preserves the frozen B0 sources, Mask-only descriptor, 2,417-parameter budget, 4,800 updates, optimizer settings, and 85/7.5/7.5 mixture.",
                "No test dataset or metric is read during training. Hyperparameters are fixed without a test-informed sweep.",
                "",
            ]
        ),
    )
    for shard_index in range(num_shards):
        assigned = [
            _source_id(source)
            for index, source in enumerate(sources)
            if index % num_shards == shard_index
        ]
        _new_json(
            _state_path(shard_index, num_shards),
            {
                "protocol_manifest_sha256": manifest["manifest_sha256"],
                "shard_index": shard_index,
                "num_shards": num_shards,
                "assigned_units": assigned,
                "completed_units": [],
                "status": "READY_FOR_SOFT_PRESERVATION_TRAINING",
                "test_metrics_used": False,
            },
        )
    print(json.dumps({"status": "SEALED", "protocol_sha256": manifest["manifest_sha256"],
                      "units": len(sources), "num_shards": num_shards}, indent=2))


def preflight() -> None:
    manifest = _load_manifest()
    num_shards = int(manifest["operational_shards"])
    assigned: list[str] = []
    for shard_index in range(num_shards):
        state = _read(_state_path(shard_index, num_shards))
        if state.get("protocol_manifest_sha256") != manifest["manifest_sha256"]:
            raise ValueError("Training state protocol mismatch")
        if state.get("test_metrics_used") is not False:
            raise ValueError("Training state indicates test access")
        assigned.extend(state["assigned_units"])
    sources = _sources_from_manifest(manifest)
    for source in sources:
        for item in source["_sealed_files"].values():
            if not resolve_asset_path(item["path"]).is_file():
                raise FileNotFoundError(item["path"])
    expected = [_source_id(source) for source in sources]
    if sorted(assigned) != sorted(expected) or len(assigned) != len(set(assigned)):
        raise ValueError("Operational shards do not form an exact partition")
    print(json.dumps({"status": "PREFLIGHT_PASS_NO_TEST_ACCESS",
                      "protocol_sha256": manifest["manifest_sha256"],
                      "units": len(expected), "num_shards": num_shards,
                      "steps": STEP, "parameters": EXPECTED_PARAMS}, indent=2))


def train(shard_index: int) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    manifest = _load_manifest()
    num_shards = int(manifest["operational_shards"])
    if not 0 <= shard_index < num_shards:
        raise ValueError(f"shard_index must be in [0, {num_shards})")
    state_path = _state_path(shard_index, num_shards)
    state = _read(state_path)
    if state.get("protocol_manifest_sha256") != manifest["manifest_sha256"]:
        raise ValueError("Shard state protocol mismatch")
    if state.get("test_metrics_used") is not False:
        raise ValueError("Shard state indicates test access")
    assigned = set(state["assigned_units"])
    sources = [source for source in _sources_from_manifest(manifest) if _source_id(source) in assigned]
    done = set(state["completed_units"])
    for index, source in enumerate(sources, 1):
        identifier = _source_id(source)
        output = _unit_dir(source)
        if identifier in done:
            complete = _read(output / "training_complete.json")
            if complete.get("checkpoint_sha256") != _sha256(resolve_asset_path(complete["checkpoint"])):
                raise ValueError(f"Completed checkpoint hash mismatch: {identifier}")
            continue
        if output.exists():
            raise FileExistsError(f"Refusing to alter incomplete unit: {output}")
        print(json.dumps({"event": "unit_start", "shard": shard_index,
                          "index": index, "shard_total": len(sources), "source": identifier}), flush=True)
        _train_one(source, manifest["manifest_sha256"], torch.device("cuda"))
        state["completed_units"].append(identifier)
        state["status"] = "SOFT_PRESERVATION_TRAINING_IN_PROGRESS"
        _replace_json(state_path, state)
        print(json.dumps({"event": "unit_complete", "shard": shard_index,
                          "index": index, "shard_total": len(sources), "source": identifier}), flush=True)
    if set(state["completed_units"]) != assigned:
        raise RuntimeError("Shard training matrix is incomplete")
    state["status"] = "SOFT_PRESERVATION_TRAINING_COMPLETE_TEST_NOT_OPENED"
    _replace_json(state_path, state)
    print(json.dumps({"status": state["status"], "shard": shard_index,
                      "units": len(assigned), "test_metrics_used": False}, indent=2))


def finalize() -> None:
    manifest = _load_manifest()
    num_shards = int(manifest["operational_shards"])
    completed: list[str] = []
    checkpoint_hashes: dict[str, str] = {}
    for shard_index in range(num_shards):
        state = _read(_state_path(shard_index, num_shards))
        if state.get("status") != "SOFT_PRESERVATION_TRAINING_COMPLETE_TEST_NOT_OPENED":
            raise ValueError(f"Shard {shard_index} is not complete")
        completed.extend(state["completed_units"])
    sources = _sources_from_manifest(manifest)
    expected = {_source_id(source) for source in sources}
    if set(completed) != expected or len(completed) != len(expected):
        raise ValueError("Completed shards do not form the full 27-unit matrix")
    for source in sources:
        identifier = _source_id(source)
        complete = _read(_unit_dir(source) / "training_complete.json")
        checkpoint = resolve_asset_path(complete["checkpoint"])
        if complete.get("checkpoint_sha256") != _sha256(checkpoint):
            raise ValueError(f"Checkpoint hash mismatch: {identifier}")
        checkpoint_hashes[identifier] = complete["checkpoint_sha256"]
    _new_json(
        resolve_asset_path(ROOT / "training_complete.json"),
        {
            "status": "SOFT_PRESERVATION_TRAINING_COMPLETE_TEST_NOT_OPENED",
            "protocol_manifest_sha256": manifest["manifest_sha256"],
            "completed_units": len(expected),
            "checkpoint_sha256": checkpoint_hashes,
            "test_metrics_used": False,
        },
    )
    print(json.dumps({"status": "TRAINING_COMPLETE_TEST_NOT_OPENED", "units": len(expected)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--initialize", action="store_true")
    actions.add_argument("--preflight-only", action="store_true")
    actions.add_argument("--train", action="store_true")
    actions.add_argument("--finalize", action="store_true")
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if args.initialize:
        initialize(args.num_shards)
    elif args.preflight_only:
        preflight()
    elif args.train:
        train(args.shard_index)
    else:
        finalize()


if __name__ == "__main__":
    main()
