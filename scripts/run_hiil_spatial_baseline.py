"""Train a validation-only HIIL + Legacy CenterMamba baseline.

This is a functional PyTorch port of the public UniNE-CHYN/HIIL-keras input
layer.  It never constructs or reads a reserved test dataset.  Formal test
evaluation is handled by a separate evaluator after protocol sealing.
"""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from lambda_mamba.data.splits import load_split
from lambda_mamba.engine.metrics import classification_metrics
from lambda_mamba.models.hiil import HIILCenterMamba
from run_baseline_diagnostic import write_json
from run_conditional_missingness_adapter import load_legacy_checkpoint, make_datasets
from run_phase10_sensor_response import PROJECT_ROOT, load_yaml, make_loader, move_view, seed_everything


SOURCE_COMMIT = "606a75b5e7e32e701441cac2ccefffd5c625c064"
TREE_DEPTH = 8
ACCEPTABLE_MISSING = 0.1
FORMAL_STEPS = 4800
SCENES = ("hanchuan", "honghu", "salinas")
FOLDS = ("rep_fold_1", "rep_fold_2", "rep_fold_3")
INIT_SEEDS = (20260911, 20260912, 20260913)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(path: str | Path) -> Path:
    value = resolve_asset_path(path)
    if value.is_absolute():
        return value
    return resolve_asset_path(PROJECT_ROOT / value)


def _sources() -> list[dict[str, Any]]:
    manifest_path = resolve_asset_path(PROJECT_ROOT / "final_model_confirmation/final_model_confirmation_training_manifest.json")
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = list(document["reused_completed_arm"]["sources"])
    if len(sources) != 27:
        raise ValueError(f"Expected 27 CenterMamba sources, found {len(sources)}")
    return sources


def _select_source(scene: str, fold: str, initialization: int) -> dict[str, Any]:
    matched = [
        source
        for source in _sources()
        if source["scene"] == scene
        and source["fold"] == fold
        and int(source["initialization"]) == initialization
    ]
    if len(matched) != 1:
        raise ValueError(f"Expected one source for {(scene, fold, initialization)}, found {len(matched)}")
    return matched[0]


@torch.no_grad()
def evaluate_hiil(
    model: HIILCenterMamba,
    dataset,
    config: dict[str, Any],
    device: torch.device,
    classes: int,
    seed: int,
) -> dict[str, Any]:
    model.eval()
    truth: list[np.ndarray] = []
    prediction: list[np.ndarray] = []
    loss_sum = 0.0
    count = 0
    valid_fraction_sum = 0.0
    valid_fraction_min = 1.0
    for batch in make_loader(dataset, config, shuffle=False, seed=seed):
        x, _, mask, y = move_view(batch, device)
        logits, output_validity = model(x, mask, return_input_validity=True)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite HIIL logits")
        loss_sum += float(torch.nn.functional.cross_entropy(logits, y, reduction="sum"))
        count += len(y)
        truth.append(y.cpu().numpy())
        prediction.append(logits.argmax(dim=-1).cpu().numpy())
        fractions = output_validity.float().mean(dim=1)
        valid_fraction_sum += float(fractions.sum().item())
        valid_fraction_min = min(valid_fraction_min, float(fractions.min().item()))
    return {
        **classification_metrics(np.concatenate(truth), np.concatenate(prediction), classes),
        "loss": loss_sum / count,
        "samples": count,
        "hiil_valid_output_fraction_mean": valid_fraction_sum / count,
        "hiil_valid_output_fraction_min": valid_fraction_min,
    }


@torch.no_grad()
def clean_prediction_drift(
    model: HIILCenterMamba,
    b0,
    dataset,
    config: dict[str, Any],
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    model.eval()
    b0.eval()
    count = 0
    mismatch = 0
    hiil_correct = 0
    b0_correct = 0
    for batch in make_loader(dataset, config, shuffle=False, seed=seed):
        x, _, mask, y = move_view(batch, device)
        hiil_logits = model(x, mask)
        b0_logits = b0(x)
        hiil_prediction = hiil_logits.argmax(dim=-1)
        b0_prediction = b0_logits.argmax(dim=-1)
        count += len(y)
        mismatch += int((hiil_prediction != b0_prediction).sum().item())
        hiil_correct += int((hiil_prediction == y).sum().item())
        b0_correct += int((b0_prediction == y).sum().item())
    return {
        "samples": count,
        "prediction_mismatches": mismatch,
        "prediction_mismatch_rate": mismatch / count,
        "hiil_clean_oa": hiil_correct / count,
        "matched_b0_clean_oa": b0_correct / count,
        "delta_clean_oa": (hiil_correct - b0_correct) / count,
        "exact_clean_equivalence": mismatch == 0,
        "note": "HIIL is a separately trained robust classifier; exact equivalence is audited but not expected.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--fold", choices=FOLDS, required=True)
    parser.add_argument("--init-seed", choices=INIT_SEEDS, type=int, required=True)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--scope", choices=("development", "formal_training"), default="development")
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.scope == "formal_training" and args.steps != FORMAL_STEPS:
        parser.error(f"Formal training is frozen to {FORMAL_STEPS} updates")
    if not torch.cuda.is_available():
        raise RuntimeError("HIIL CenterMamba training requires CUDA")

    source = _select_source(args.scene, args.fold, args.init_seed)
    files = source["files"]
    config_path = _resolve(files["config_path"]["path"])
    data_path = _resolve(files["data_path"]["path"])
    split_path = _resolve(files["split_path"]["path"])
    b0_path = _resolve(files["clean_checkpoint"]["path"])
    for name, path, expected in (
        ("config", config_path, files["config_path"]["sha256"]),
        ("dataset", data_path, files["data_path"]["sha256"]),
        ("split", split_path, files["split_path"]["sha256"]),
        ("B0", b0_path, files["clean_checkpoint"]["sha256"]),
    ):
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"Frozen {name} source is missing or changed: {path}")

    config = load_yaml(config_path)
    data = load_yaml(data_path)
    split, split_metadata = load_split(split_path, expected_digest=source["split_sha256"])
    if str(split_metadata["sha256"]) != source["split_sha256"]:
        raise ValueError("Split semantic digest drift")
    seed_everything(args.init_seed)
    scene, _, mean, std, clean_train, training_set, validation_sets = make_datasets(
        config, data, args.init_seed, split_override=split
    )
    canonical_wavelength = clean_train[0]["wavelength_nm"].numpy()
    low = float(canonical_wavelength[0])
    high = float(canonical_wavelength[-1])
    device = torch.device("cuda")
    seed_everything(args.init_seed)
    model = HIILCenterMamba(
        input_wavelength_nm=canonical_wavelength,
        band_mean=mean,
        band_std=std,
        output_wavelength_min=low,
        output_wavelength_max=high,
        tree_depth=TREE_DEPTH,
        acceptable_missing=ACCEPTABLE_MISSING,
        hidden_dim=64,
        num_classes=int(data["num_classes"]),
        softmax_mode="legacy_explicit",
    ).to(device)
    b0, b0_payload = load_legacy_checkpoint(
        b0_path,
        in_features=scene.cube.shape[-1],
        hidden_dim=64,
        num_classes=int(data["num_classes"]),
        expected_split_sha256=source["split_sha256"],
        device=device,
    )
    if int(b0_payload.get("step", -1)) != FORMAL_STEPS:
        raise ValueError("Matched B0 is not the frozen 4,800-update checkpoint")
    for parameter in b0.parameters():
        parameter.requires_grad_(False)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    base = args.output_root or (
        resolve_asset_path(PROJECT_ROOT / ("runs/jprs_hiil_development" if args.scope == "development" else "runs/jprs_hiil_formal"))
    )
    output = base / args.scene / args.fold / f"init_{args.init_seed}" / stamp
    output.mkdir(parents=True, exist_ok=False)
    method = {
        "name": "HIIL + Legacy CenterMamba",
        "role": "missing-band-specific prior baseline",
        "source_repository": "https://github.com/UniNE-CHYN/HIIL-keras",
        "source_commit": SOURCE_COMMIT,
        "port_scope": "fixed HIIL factor construction preserved; tensor layout adapted from spectra to every patch pixel",
        "tree_depth": TREE_DEPTH,
        "output_features": 2**TREE_DEPTH,
        "acceptable_missing": ACCEPTABLE_MISSING,
        "output_wavelength_min_nm": low,
        "output_wavelength_max_nm": high,
        "output_range_rule": "first and last canonical scene wavelengths; fixed before test",
        "training_mixture": {"clean": 0.85, "random_drop_30": 0.075, "contiguous_drop_20": 0.075},
        "optimizer": "AdamW",
        "learning_rate": float(config["train"]["learning_rate"]),
        "weight_decay": float(config["train"]["weight_decay"]),
        "batch_size": int(config["train"]["batch_size"]),
        "softmax_mode": "legacy_explicit",
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "fixed_input_parameters": int(model.input_layer.factors.numel()),
    }
    write_json(
        output / "training_manifest.json",
        {
            "status": "STARTED_VALIDATION_ONLY",
            "scope": args.scope,
            "test_data_accessed": False,
            "source": {"scene": args.scene, "fold": args.fold, "initialization": args.init_seed},
            "split_sha256": source["split_sha256"],
            "steps": args.steps,
            "method": method,
            "code_sha256": _sha256(Path(__file__).resolve()),
            "hiil_module_sha256": _sha256(resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/models/hiil.py")),
        },
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["train"]["learning_rate"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )
    loader = make_loader(training_set, config, shuffle=True, seed=args.init_seed)
    iterator = iter(loader)
    loss_sum = 0.0
    sample_count = 0
    started = time.perf_counter()
    with (output / "training_progress.jsonl").open("x", encoding="utf-8") as log:
        for step in range(1, args.steps + 1):
            model.train()
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            x, _, mask, y = move_view(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, mask)
            loss = torch.nn.functional.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite HIIL loss at update {step}")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach().item()) * len(y)
            sample_count += len(y)
            if step % 50 == 0 or step == args.steps:
                record = {
                    "step": step,
                    "target": args.steps,
                    "mean_train_loss": loss_sum / sample_count,
                    "elapsed_seconds": time.perf_counter() - started,
                }
                log.write(json.dumps(record, sort_keys=True) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)

    validation = {
        name: evaluate_hiil(model, dataset, config, device, int(data["num_classes"]), args.init_seed)
        for name, dataset in validation_sets.items()
    }
    drift = clean_prediction_drift(
        model, b0, validation_sets["clean"], config, device, args.init_seed
    )
    checkpoint = output / f"hiil_centermamba_{args.steps}.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "step": args.steps,
            "split_sha256": source["split_sha256"],
            "method": method,
            "scope": args.scope,
        },
        checkpoint,
    )
    report = {
        "status": "COMPLETED_VALIDATION_ONLY",
        "scope": args.scope,
        "test_data_accessed": False,
        "source": {"scene": args.scene, "fold": args.fold, "initialization": args.init_seed},
        "split_sha256": source["split_sha256"],
        "steps": args.steps,
        "elapsed_seconds": time.perf_counter() - started,
        "training_mean_loss": loss_sum / sample_count,
        "method": method,
        "validation": validation,
        "clean_prediction_drift_vs_matched_b0": drift,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
    }
    write_json(output / "validation_report.json", report)
    print(json.dumps({"status": report["status"], "output": str(output), "elapsed_seconds": report["elapsed_seconds"], "validation": validation, "clean_drift": drift}), flush=True)


if __name__ == "__main__":
    main()

