"""Train only the sealed Mask-only CMA attribution arm; never read test patches.

The Full descriptor arm is the already sealed 27-unit CMA-v1 matrix at step
4800.  This program creates a pretraining manifest, then trains only its
paired Mask-only counterpart using the same spatial splits, initialization
seeds, B0 checkpoints, optimization settings, augmentation mixture, and
adaptation length.  No test dataset or test metric is constructed here.
"""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

import evaluate_cma_v1_spatial_replication as primary
from lambda_mamba.models.conditional_missingness_adapter import ConditionalMissingnessAdapter
from run_conditional_missingness_adapter import load_legacy_checkpoint, make_datasets
from run_phase10_sensor_response import PROJECT_ROOT, load_yaml, make_loader, move_view, seed_everything
from lambda_mamba.data.splits import load_split


PROTOCOL_VERSION = "cma_v1_wavelength_attribution_v1"
STEP = 4800
EXPECTED_PARAMS = 2417
ROOT = resolve_asset_path(PROJECT_ROOT / "final_wavelength_attribution")


def canonical_sha256(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_new_text(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_new_json(path: Path, payload: dict[str, Any]) -> None:
    write_new_text(path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_state(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def source_key(source: dict[str, Any]) -> tuple[str, str, int]:
    key = source["key"]
    return str(key["scene"]), str(key["fold"]), int(key["initialization"])


def source_id(source: dict[str, Any]) -> str:
    scene, fold, initialization = source_key(source)
    return f"{scene}__{fold}__init_{initialization}"


def source_summary(source: dict[str, Any]) -> dict[str, Any]:
    return primary.source_manifest(source)


def fixed_descriptor_config(variant: str) -> dict[str, Any]:
    if variant not in {"full_descriptor", "mask_only_descriptor"}:
        raise ValueError(variant)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "variant": variant,
        "backbone": "frozen Legacy CenterMamba",
        "classifier": "frozen",
        "bottleneck_dim": 16,
        "descriptor_width": 8,
        "include_wavelength": variant == "full_descriptor",
        "mask_only_representation": (
            "not applicable" if variant == "full_descriptor"
            else "fixed width retained; the four wavelength-geometry slots are deterministically zero"
        ),
        "expected_trainable_parameters": EXPECTED_PARAMS,
        "adaptation_steps": STEP,
        "training_mixture": {"clean": 0.85, "random_drop_30": 0.075, "contiguous_drop_20": 0.075},
        "split_and_initialization": "reuse the 27 sealed CenterMamba source units exactly",
        "test_metrics_used_before_training": False,
    }


def training_manifest(sources: list[dict[str, Any]]) -> dict[str, Any]:
    full_sources = [source_summary(source) for source in sources]
    return {
        "protocol_version": PROTOCOL_VERSION,
        "status": "SEALED_BEFORE_MASK_ONLY_TRAINING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "final wavelength-geometry attribution; train Mask-only only and reuse frozen Full CMA-v1",
        "test_access": {
            "mask_only_test_metrics_opened": False,
            "full_realistic_results_preexisting": True,
            "full_realistic_results_path": "final_evidence/realistic_degradation/realistic_degradation_results.csv",
            "full_seen_unseen_results_path": "reports/spatial_replication/cma_v1_spatial_replication_results.json",
        },
        "full_descriptor": {
            "status": "REUSED_FROZEN_CMA_V1",
            "definition": fixed_descriptor_config("full_descriptor"),
            "sources": full_sources,
        },
        "mask_only_descriptor": {
            "status": "TRAINING_PENDING",
            "definition": fixed_descriptor_config("mask_only_descriptor"),
            "required_units": 27,
            "test_metrics_used_before_training": False,
        },
        "primary_evaluation": {
            "families": ["absorption_related", "spectral_edge", "irregular_sensor_style", "overall_realistic_family"],
            "sealed_realistic_protocol": {
                "path": "final_evidence/realistic_degradation/realistic_degradation_protocol_manifest.json",
                "sha256": "05e01ba29525f5f0d690a42123bfe4ca9ffa82604b988f92816ec028a3d364bc",
            },
        },
        "secondary_evaluation": ["seen", "unseen_severity"],
        "statistical_unit": "spatial fold after averaging three initialization seeds",
        "decision_rule": {
            "WAVELENGTH_SUPPORTED": {
                "overall_realistic_mean_gt_zero": True,
                "overall_realistic_ci95_lower_gt_zero": True,
                "full_better_folds_at_least": 7,
                "positive_realistic_families_at_least": 2,
                "scenes_with_nonnegative_realistic_mean_at_least": 2,
            },
            "NEGATIVE": {
                "overall_realistic_ci95_upper_lt_zero": True,
                "or_full_better_folds_at_most": 3,
            },
            "otherwise": "NEUTRAL",
        },
        "forbidden_after_this_protocol": [
            "hyperparameter changes", "mask changes", "wavelength-window changes", "new adapter/gate/loss",
            "additional backbone attribution unless this protocol is WAVELENGTH_SUPPORTED",
        ],
        "training_runner": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
    }


def validate_manifest() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path = resolve_asset_path(ROOT / "wavelength_attribution_training_manifest.json")
    manifest = read_json(manifest_path)
    claimed = manifest.pop("manifest_sha256", None)
    if claimed != canonical_sha256(manifest):
        raise ValueError("Training manifest semantic SHA-256 mismatch")
    manifest["manifest_sha256"] = claimed
    if manifest.get("protocol_version") != PROTOCOL_VERSION or manifest.get("status") != "SEALED_BEFORE_MASK_ONLY_TRAINING":
        raise ValueError("Unexpected final-attribution training protocol")
    if manifest.get("test_access", {}).get("mask_only_test_metrics_opened") is not False:
        raise ValueError("Mask-only test metrics were opened before training")
    if manifest.get("training_runner", {}).get("sha256") != sha256_file(Path(__file__).resolve()):
        raise ValueError("Training runner changed after protocol seal")
    split_manifest, _ = primary.verify_preregistration()
    sources = primary.collect_sources(split_manifest)
    recorded = {
        (str(item["scene"]), str(item["fold"]), int(item["initialization"])): item
        for item in manifest["full_descriptor"]["sources"]
    }
    if len(recorded) != 27:
        raise ValueError("Training protocol does not contain 27 frozen Full sources")
    for source in sources:
        if source_summary(source) != recorded.get(source_key(source)):
            raise ValueError(f"Frozen Full source changed: {source_id(source)}")
    return manifest, sources


@torch.no_grad()
def clean_equivalence_audit(
    model: ConditionalMissingnessAdapter,
    clean_dataset,
    config: dict[str, Any],
    device: torch.device,
    initialization: int,
) -> dict[str, Any]:
    model.eval()
    sample_count = mismatch = 0
    max_difference = gate_max = output_max = 0.0
    for batch in make_loader(clean_dataset, config, shuffle=False, seed=initialization):
        x, wavelength, mask, _ = move_view(batch, device)
        base_logits = model.backbone(x)
        adapter_logits, diagnostics = model(x, mask, wavelength, return_diagnostics=True)
        mismatch += int((base_logits.argmax(dim=-1) != adapter_logits.argmax(dim=-1)).sum().item())
        max_difference = max(max_difference, float((base_logits - adapter_logits).abs().max().item()))
        gate_max = max(gate_max, float(diagnostics.gate.abs().max().item()))
        output_max = max(output_max, float(diagnostics.adapter_output_norm.abs().max().item()))
        sample_count += len(x)
    result = {
        "samples": sample_count,
        "clean_prediction_mismatch": mismatch,
        "max_clean_logit_difference": max_difference,
        "clean_gate_max": gate_max,
        "gated_adapter_output_norm_max": output_max,
    }
    result["status"] = "PASS" if (
        mismatch == 0 and max_difference == 0.0 and gate_max == 0.0 and output_max == 0.0
    ) else "FAIL"
    return result


def unit_dir(source: dict[str, Any]) -> Path:
    key = source["key"]
    return resolve_asset_path(ROOT / "runs") / str(key["scene"]) / str(key["fold"]) / f"init_{key['initialization']}"


def completed_unit(path: Path, source: dict[str, Any], protocol_sha: str) -> bool:
    complete_path = path / "training_complete.json"
    checkpoint_path = path / f"conditional_adapter_mask_only_{STEP}.pt"
    if not complete_path.is_file() or not checkpoint_path.is_file():
        return False
    complete = read_json(complete_path)
    if complete.get("source") != source["key"] or complete.get("protocol_manifest_sha256") != protocol_sha:
        raise ValueError(f"Existing completed unit does not match protocol: {path}")
    if complete.get("checkpoint_sha256") != sha256_file(checkpoint_path):
        raise ValueError(f"Checkpoint checksum mismatch: {checkpoint_path}")
    return True


def train_one(source: dict[str, Any], protocol_sha: str) -> dict[str, Any]:
    output = unit_dir(source)
    if output.exists():
        raise FileExistsError(f"Incomplete existing unit is not overwritten: {output}")
    output.mkdir(parents=True, exist_ok=False)
    key = source["key"]
    initialization = int(key["initialization"])
    config = load_yaml(source["config_path"])
    data = load_yaml(source["data_path"])
    split, split_meta = load_split(source["split_path"], expected_digest=source["split_sha256"])
    if str(split_meta["sha256"]) != source["split_sha256"]:
        raise ValueError("Loaded split digest differs from frozen source")
    seed_everything(initialization)
    scene, _, _, _, train, training_set, _ = make_datasets(config, data, initialization, split_override=split)
    device = torch.device("cuda")
    backbone, clean_payload = load_legacy_checkpoint(
        source["clean_checkpoint"], in_features=scene.cube.shape[-1], hidden_dim=64,
        num_classes=int(data["num_classes"]), expected_split_sha256=source["split_sha256"], device=device,
    )
    if int(clean_payload.get("step", -1)) != STEP:
        raise ValueError("Frozen B0 checkpoint is not at step 4800")
    model = ConditionalMissingnessAdapter(
        backbone, feature_dim=64, bottleneck_dim=16, include_wavelength=False,
    ).to(device)
    parameter_count = model.trainable_parameter_count()
    if parameter_count != EXPECTED_PARAMS:
        raise ValueError(f"Mask-only parameter budget changed: {parameter_count}")
    audit = clean_equivalence_audit(model, train, config, device, initialization)
    manifest = {
        "protocol_manifest_sha256": protocol_sha,
        "source": key,
        "frozen_full_source": source_summary(source),
        "variant": "mask_only_descriptor",
        "include_wavelength": False,
        "descriptor_width": 8,
        "trainable_parameters": parameter_count,
        "adaptation_steps": STEP,
        "training_mixture": {"clean": 0.85, "random_drop_30": 0.075, "contiguous_drop_20": 0.075},
        "test_metrics_used": False,
        "clean_equivalence": audit,
    }
    write_new_json(output / "training_manifest.json", manifest)
    if audit["status"] != "PASS":
        write_new_json(output / "training_failed.json", {"reason": "clean-equivalence failure", **manifest})
        raise RuntimeError(f"Mask-only clean-equivalence failure: {source_id(source)}")

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(config["train"]["learning_rate"]), weight_decay=float(config["train"]["weight_decay"]),
    )
    loader = make_loader(training_set, config, shuffle=True, seed=initialization)
    iterator = iter(loader)
    log_path = output / "training_progress.jsonl"
    loss_sum = corrupt_loss_sum = 0.0
    sample_count = corrupt_count = 0
    with log_path.open("x", encoding="utf-8") as log:
        for step in range(1, STEP + 1):
            model.train()
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            x, wavelength, mask, y = move_view(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, mask, wavelength)
            sample_losses = torch.nn.functional.cross_entropy(logits, y, reduction="none")
            loss = sample_losses.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite Mask-only loss at step {step}")
            loss.backward()
            optimizer.step()
            is_corrupt = ~mask.all(dim=1)
            loss_sum += float(sample_losses.detach().sum().item())
            sample_count += len(y)
            if torch.any(is_corrupt):
                corrupt_loss_sum += float(sample_losses.detach()[is_corrupt].sum().item())
                corrupt_count += int(is_corrupt.sum().item())
            if step % 25 == 0 or step == STEP:
                event = {
                    "event": "training_progress", "source": key, "step": step, "target_step": STEP,
                    "train_loss_all": loss_sum / sample_count,
                    "train_loss_corrupt": corrupt_loss_sum / corrupt_count if corrupt_count else None,
                    "corrupt_samples": corrupt_count,
                }
                log.write(json.dumps(event, sort_keys=True) + "\n")
                log.flush()
                print(json.dumps(event), flush=True)

    checkpoint_path = output / f"conditional_adapter_mask_only_{STEP}.pt"
    temporary_checkpoint = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    torch.save({
        "model": model.state_dict(), "step": STEP, "split_sha256": source["split_sha256"],
        "descriptor_mode": "mask_only", "include_wavelength": False,
        "protocol_manifest_sha256": protocol_sha, "trainable_parameters": parameter_count,
    }, temporary_checkpoint)
    temporary_checkpoint.replace(checkpoint_path)
    complete = {
        "status": "COMPLETE_MASK_ONLY_TRAINING_NO_TEST_METRICS",
        "source": key,
        "protocol_manifest_sha256": protocol_sha,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "clean_equivalence": audit,
        "trainable_parameters": parameter_count,
        "adaptation_steps": STEP,
        "test_metrics_used": False,
    }
    write_new_json(output / "training_complete.json", complete)
    del model
    torch.cuda.empty_cache()
    return complete


def initialize() -> None:
    if ROOT.exists():
        raise FileExistsError(f"Final-attribution directory already exists: {ROOT}")
    split_manifest, _ = primary.verify_preregistration()
    sources = primary.collect_sources(split_manifest)
    ROOT.mkdir(parents=True, exist_ok=False)
    full_config = fixed_descriptor_config("full_descriptor")
    mask_config = fixed_descriptor_config("mask_only_descriptor")
    write_new_text(resolve_asset_path(ROOT / "configs") / "full_descriptor.yaml", json.dumps(full_config, indent=2, sort_keys=True) + "\n")
    write_new_text(resolve_asset_path(ROOT / "configs") / "mask_only_descriptor.yaml", json.dumps(mask_config, indent=2, sort_keys=True) + "\n")
    manifest = training_manifest(sources)
    manifest["configs"] = {
        "full_descriptor": {"path": "configs/full_descriptor.yaml", "sha256": sha256_file(resolve_asset_path(ROOT / "configs") / "full_descriptor.yaml")},
        "mask_only_descriptor": {"path": "configs/mask_only_descriptor.yaml", "sha256": sha256_file(resolve_asset_path(ROOT / "configs") / "mask_only_descriptor.yaml")},
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    write_new_json(resolve_asset_path(ROOT / "wavelength_attribution_training_manifest.json"), manifest)
    write_new_text(resolve_asset_path(ROOT / "wavelength_attribution_training_manifest.md"), "\n".join([
        "# CMA-v1 Wavelength Attribution Training Seal", "",
        f"Protocol: `{PROTOCOL_VERSION}`", f"Semantic SHA-256: `{manifest['manifest_sha256']}`", "",
        "The Full descriptor arm is the frozen 27-unit CMA-v1 matrix at step 4800.",
        "The sole new arm is Mask-only, with the same eight descriptor slots, where the four wavelength slots are deterministically zero.",
        "Mask-only test metrics are not opened by this training protocol.",
        "", "## Fixed Training", "",
        "- Three scenes, three spatial folds per scene, three initialization seeds per fold (27 units).",
        "- Frozen B0/classifier, bottleneck 16, AdamW settings from each frozen source configuration.",
        "- 4,800 adaptation steps; 85% clean, 7.5% Random-30, 7.5% Contiguous-20.",
        "- No model, mask, wavelength interval, evaluation, or hyperparameter selection is allowed after this seal.",
        "", "## Attribution Decision", "",
        "WAVELENGTH-SUPPORTED requires a positive overall realistic-family mean, lower bootstrap CI above zero, at least 7/9 positive folds, at least two positive realistic families, and nonnegative realistic means in at least two scenes.",
        "Otherwise the outcome is NEUTRAL unless the predeclared NEGATIVE rule is met.", "",
    ]))
    state = {
        "protocol_manifest_sha256": manifest["manifest_sha256"], "test_metrics_used": False,
        "completed_units": [], "status": "READY_FOR_MASK_ONLY_TRAINING",
    }
    write_new_json(resolve_asset_path(ROOT / "training_state.json"), state)
    print(json.dumps({"status": state["status"], "sources": len(sources), "protocol_sha256": manifest["manifest_sha256"]}, indent=2))


def run_training() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Final attribution training requires CUDA")
    manifest, sources = validate_manifest()
    state_path = resolve_asset_path(ROOT / "training_state.json")
    state = read_json(state_path)
    if state.get("protocol_manifest_sha256") != manifest["manifest_sha256"] or state.get("test_metrics_used") is not False:
        raise ValueError("Training state does not match the sealed no-test protocol")
    completed = {tuple((str(item["scene"]), str(item["fold"]), int(item["initialization"]))) for item in state["completed_units"]}
    for index, source in enumerate(sources, start=1):
        key = source_key(source)
        output = unit_dir(source)
        if key in completed:
            if not completed_unit(output, source, manifest["manifest_sha256"]):
                raise ValueError(f"Completed state does not match output: {source_id(source)}")
            continue
        if output.exists():
            raise FileExistsError(f"Cannot replace interrupted unit: {output}")
        print(json.dumps({"event": "unit_start", "index": index, "total": len(sources), **source["key"]}), flush=True)
        complete = train_one(source, manifest["manifest_sha256"])
        state["completed_units"].append({**source["key"], "checkpoint_sha256": complete["checkpoint_sha256"]})
        state["status"] = "MASK_ONLY_TRAINING_IN_PROGRESS"
        write_state(state_path, state)
        print(json.dumps({"event": "unit_complete", "index": index, "total": len(sources), **source["key"]}), flush=True)
    if len(state["completed_units"]) != 27:
        raise RuntimeError("Training matrix is incomplete")
    state["status"] = "MASK_ONLY_TRAINING_COMPLETE_TEST_NOT_OPENED"
    write_state(state_path, state)
    print(json.dumps({"status": state["status"], "units": len(state["completed_units"]), "test_metrics_used": False}, indent=2))


def preflight() -> None:
    manifest, sources = validate_manifest()
    state = read_json(resolve_asset_path(ROOT / "training_state.json"))
    if state.get("protocol_manifest_sha256") != manifest["manifest_sha256"]:
        raise ValueError("Training state protocol SHA-256 mismatch")
    print(json.dumps({
        "status": "PASS", "protocol_sha256": manifest["manifest_sha256"], "sources": len(sources),
        "mask_only_test_metrics_opened": manifest["test_access"]["mask_only_test_metrics_opened"],
        "expected_params": EXPECTED_PARAMS, "adaptation_steps": STEP,
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialize", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if sum((args.initialize, args.preflight_only, args.train)) != 1:
        parser.error("Choose exactly one of --initialize, --preflight-only, or --train")
    if args.initialize:
        initialize()
    elif args.preflight_only:
        preflight()
    else:
        run_training()


if __name__ == "__main__":
    main()
