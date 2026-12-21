"""Run the preregistered frozen-backbone conditional-adapter screen."""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import ConcatDataset

from lambda_mamba.data.corruptions import FixedGridSpectralCorruptionDataset
from lambda_mamba.data.splits import load_split
from lambda_mamba.models.centermamba_adapter import CenterMambaAdapter
from lambda_mamba.models.conditional_missingness_adapter import (
    ConditionalMissingnessAdapter,
    DESCRIPTOR_NAMES,
)
from run_baseline_diagnostic import audit_scene, write_json
from run_phase10_sensor_response import (
    PROJECT_ROOT,
    EnviScene,
    HyperspectralPatchDataset,
    classification_metrics,
    compute_band_statistics,
    load_yaml,
    make_loader,
    make_stratified_split,
    move_view,
    save_split,
    seed_everything,
)


UNSEEN_NAMES = (
    "random_drop_10",
    "random_drop_50",
    "contiguous_drop_10",
    "contiguous_drop_30",
)


def load_legacy_checkpoint(
    checkpoint_path: Path,
    *,
    in_features: int,
    hidden_dim: int,
    num_classes: int,
    expected_split_sha256: str,
    device: torch.device,
) -> tuple[CenterMambaAdapter, dict[str, Any]]:
    payload = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_digest = payload.get("split_sha256")
    if checkpoint_digest != expected_split_sha256:
        raise ValueError(
            f"Checkpoint split mismatch: expected {expected_split_sha256}, got {checkpoint_digest}"
        )
    model = CenterMambaAdapter(
        in_features=in_features,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        softmax_mode="legacy_explicit",
    )
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device), payload


def make_datasets(
    config: dict,
    data: dict,
    seed: int,
    *,
    split_override: dict[str, np.ndarray] | None = None,
):
    root = resolve_asset_path(PROJECT_ROOT / data["directory"])
    scene = EnviScene.open(
        root / data["cube_header"],
        root / data["cube_file"],
        root / data["label_header"],
        root / data["label_file"],
        scene_id=data["scene_id"],
        sensor_id=data["sensor_id"],
    )
    split = split_override
    if split is None:
        split = make_stratified_split(
            scene.labels,
            seed=seed,
            **{
                key: config["split"][key]
                for key in ("train_per_class", "val_per_class", "test_per_class")
            },
        )
    mean, std = compute_band_statistics(scene.cube, split["train"])
    train = HyperspectralPatchDataset(
        scene,
        split["train"],
        patch_size=config["patch_size"],
        band_mean=mean,
        band_std=std,
        split_id=f"conditional-adapter:{seed}:train",
    )
    val = HyperspectralPatchDataset(
        scene,
        split["val"],
        patch_size=config["patch_size"],
        band_mean=mean,
        band_std=std,
        split_id=f"conditional-adapter:{seed}:val",
    )
    train_corruptions = [
        FixedGridSpectralCorruptionDataset(
            train,
            corruption=spec["type"],
            severity=spec["severity"],
            seed=seed,
        )
        for spec in config["training_augmentations"]
    ]
    if len(train_corruptions) != 2:
        raise ValueError("The frozen 85:15 screen expects exactly two corruption types")
    training_set = ConcatDataset(
        [train] * 34 + [train_corruptions[0]] * 3 + [train_corruptions[1]] * 3
    )
    evaluation_sets: dict[str, Any] = {"clean": val}
    for spec in config["evaluation"]["corruptions"]:
        evaluation_sets[spec["name"]] = FixedGridSpectralCorruptionDataset(
            val,
            corruption=spec["type"],
            severity=spec["severity"],
            seed=seed,
        )
    return scene, split, mean, std, train, training_set, evaluation_sets


@torch.no_grad()
def evaluate_base(model, dataset, config, device, classes, seed) -> dict:
    model.eval()
    truth, prediction = [], []
    loss_sum = 0.0
    count = 0
    for batch in make_loader(dataset, config, shuffle=False, seed=seed):
        x, _, _, y = move_view(batch, device)
        logits = model(x)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite base-model logits")
        loss_sum += float(torch.nn.functional.cross_entropy(logits, y, reduction="sum"))
        count += len(y)
        truth.append(y.cpu().numpy())
        prediction.append(logits.argmax(-1).cpu().numpy())
    return {
        **classification_metrics(np.concatenate(truth), np.concatenate(prediction), classes),
        "loss": loss_sum / count,
        "samples": count,
    }


@torch.no_grad()
def evaluate_adapter(model, dataset, config, device, classes, seed) -> dict:
    model.eval()
    truth, prediction = [], []
    gates, raw_norms, output_norms = [], [], []
    loss_sum = 0.0
    count = 0
    for batch in make_loader(dataset, config, shuffle=False, seed=seed):
        x, wavelength, mask, y = move_view(batch, device)
        logits, diagnostics = model(
            x, mask, wavelength, return_diagnostics=True
        )
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite adapter-model logits")
        loss_sum += float(torch.nn.functional.cross_entropy(logits, y, reduction="sum"))
        count += len(y)
        truth.append(y.cpu().numpy())
        prediction.append(logits.argmax(-1).cpu().numpy())
        gates.append(diagnostics.gate.cpu())
        raw_norms.append(diagnostics.raw_correction_norm.cpu())
        output_norms.append(diagnostics.adapter_output_norm.cpu())
    gate = torch.cat(gates)
    raw_norm = torch.cat(raw_norms)
    output_norm = torch.cat(output_norms)
    return {
        **classification_metrics(np.concatenate(truth), np.concatenate(prediction), classes),
        "loss": loss_sum / count,
        "samples": count,
        "adapter_diagnostics": {
            "gate_mean": float(gate.mean()),
            "gate_std": float(gate.std(unbiased=False)),
            "gate_min": float(gate.min()),
            "gate_max": float(gate.max()),
            "raw_correction_norm_mean": float(raw_norm.mean()),
            "adapter_output_norm_mean": float(output_norm.mean()),
            "adapter_output_norm_max": float(output_norm.max()),
        },
    }


@torch.no_grad()
def clean_equivalence(
    model: ConditionalMissingnessAdapter,
    clean_dataset,
    config: dict,
    device: torch.device,
    seed: int,
    required_samples: int,
) -> dict:
    model.eval()
    differences, gates, output_norms = [], [], []
    sample_count = 0
    for batch in make_loader(clean_dataset, config, shuffle=False, seed=seed):
        x, wavelength, mask, _ = move_view(batch, device)
        base_logits = model.backbone(x)
        adapter_logits, diagnostics = model(
            x, mask, wavelength, return_diagnostics=True
        )
        remaining = required_samples - sample_count
        take = min(len(x), remaining)
        differences.append((base_logits[:take] - adapter_logits[:take]).abs().cpu())
        gates.append(diagnostics.gate[:take].cpu())
        output_norms.append(diagnostics.adapter_output_norm[:take].cpu())
        sample_count += take
        if sample_count >= required_samples:
            break
    if sample_count < required_samples:
        raise ValueError(f"Clean equivalence requested {required_samples} samples, found {sample_count}")
    difference = torch.cat(differences)
    gate = torch.cat(gates)
    output_norm = torch.cat(output_norms)
    result = {
        "status": "PASS" if float(difference.max()) <= 1e-5 else "FAIL",
        "samples": sample_count,
        "threshold": 1e-5,
        "max_abs_diff": float(difference.max()),
        "mean_abs_diff": float(difference.mean()),
        "gate_min": float(gate.min()),
        "gate_max": float(gate.max()),
        "gate_mean": float(gate.mean()),
        "adapter_output_norm_mean": float(output_norm.mean()),
        "adapter_output_norm_max": float(output_norm.max()),
    }
    if result["status"] != "PASS" or result["gate_max"] != 0.0 or result["adapter_output_norm_max"] != 0.0:
        result["status"] = "FAIL"
    return result


def summarized_metrics(evaluations: dict[str, dict]) -> dict[str, Any]:
    clean = evaluations["clean"]
    per_class_accuracy = clean["per_class_accuracy"]
    return {
        "clean_oa": clean["oa"],
        "random30_oa": evaluations["random_drop_30"]["oa"],
        "contiguous20_oa": evaluations["contiguous_drop_20"]["oa"],
        "seen_mean_oa": (
            evaluations["random_drop_30"]["oa"] + evaluations["contiguous_drop_20"]["oa"]
        ) / 2,
        "unseen_mean_oa": sum(evaluations[name]["oa"] for name in UNSEEN_NAMES) / len(UNSEEN_NAMES),
        "clean_aa": clean["aa"],
        "clean_macro_f1": clean["macro_f1"],
        "clean_kappa": clean["kappa"],
        "clean_c11_accuracy": per_class_accuracy[10] if len(per_class_accuracy) > 10 else None,
        "clean_val_loss": clean["loss"],
    }


def paired_deltas(candidate: dict, baseline: dict) -> dict[str, float]:
    result = {}
    for name in (
        "clean_oa",
        "random30_oa",
        "contiguous20_oa",
        "seen_mean_oa",
        "unseen_mean_oa",
        "clean_aa",
        "clean_macro_f1",
        "clean_kappa",
        "clean_c11_accuracy",
    ):
        result[f"delta_{name}"] = (
            None if candidate[name] is None or baseline[name] is None else candidate[name] - baseline[name]
        )
    return result


def decide(b0: dict, b1: dict, b2: dict, equivalence: dict) -> tuple[str, str]:
    versus_clean = paired_deltas(b2, b0)
    mixed_seen_gain = b1["seen_mean_oa"] - b0["seen_mean_oa"]
    adapter_seen_gain = b2["seen_mean_oa"] - b0["seen_mean_oa"]
    go_a = b2["seen_mean_oa"] >= b1["seen_mean_oa"]
    go_b = (
        b2["clean_oa"] - b1["clean_oa"] >= 0.03
        and mixed_seen_gain > 0
        and adapter_seen_gain >= 0.70 * mixed_seen_gain
    )
    c11_delta = versus_clean["delta_clean_c11_accuracy"]
    c11_preserved = c11_delta is None or c11_delta >= -0.30
    base_requirements = (
        equivalence["status"] == "PASS"
        and versus_clean["delta_clean_oa"] >= -0.003
        and versus_clean["delta_random30_oa"] > 0
        and versus_clean["delta_contiguous20_oa"] > 0
        and versus_clean["delta_seen_mean_oa"] > 0
        and versus_clean["delta_unseen_mean_oa"] >= 0
        and versus_clean["delta_clean_aa"] >= -0.01
        and versus_clean["delta_clean_macro_f1"] >= -0.01
        and c11_preserved
    )
    if base_requirements and (go_a or go_b):
        branch = "GO-A" if go_a else "GO-B"
        return "GO", f"All clean-protection and robustness gates pass via {branch}."
    if (
        equivalence["status"] != "PASS"
        or versus_clean["delta_clean_oa"] < -0.01
        or versus_clean["delta_seen_mean_oa"] <= 0
    ):
        return "NO-GO", "A preregistered equivalence, clean, or Seen-robustness stop condition failed."
    return "HOLD", "The adapter shows a partial signal but does not satisfy every preregistered GO condition."


def write_equivalence_reports(report_dir: Path, report: dict, stem: str) -> None:
    write_json(report_dir / f"{stem}.json", report)
    markdown = f"""# Conditional Missingness Adapter — Clean Equivalence

**{report['status']}**

| Samples | Max absolute difference | Mean absolute difference | Gate max | Adapter output norm max |
|---:|---:|---:|---:|---:|
| {report['samples']} | {report['max_abs_diff']:.8g} | {report['mean_abs_diff']:.8g} | {report['gate_max']:.8g} | {report['adapter_output_norm_max']:.8g} |

Threshold: `max_abs_diff <= {report['threshold']}` with exactly zero clean gate and gated adapter output.
"""
    (report_dir / f"{stem}.md").write_text(
        markdown, encoding="utf-8"
    )


def format_percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.2f}%"


def write_screen_reports(report_dir: Path, report: dict, stem: str) -> None:
    write_json(report_dir / f"{stem}.json", report)
    rows = []
    for name in ("B0_clean", "B1_mixed_85_15", "B2_adapter"):
        metrics = report["summary"][name]
        rows.append(
            "| " + " | ".join(
                [
                    name,
                    format_percent(metrics["clean_oa"]),
                    format_percent(metrics["random30_oa"]),
                    format_percent(metrics["contiguous20_oa"]),
                    format_percent(metrics["seen_mean_oa"]),
                    format_percent(metrics["unseen_mean_oa"]),
                    format_percent(metrics["clean_aa"]),
                    format_percent(metrics["clean_macro_f1"]),
                    format_percent(metrics["clean_c11_accuracy"]),
                ]
            ) + " |"
        )
    versus_clean = report["deltas"]["adapter_vs_clean"]
    versus_mixed = report["deltas"]["adapter_vs_mixed"]
    markdown = f"""# Conditional Missingness Adapter — {report['scene_id']} Screen

## 1. Executive Decision

**{report['decision']}** — {report['reason']}

## 2. Frozen Setup

- Legacy CenterMamba; {report['scene_id']} fixed {report['split']['train_per_class']} train / {report['split']['val_per_class']} validation samples per class
- Seed {report['seed']}; 400-step single-seed screen; no test metrics
- Frozen backbone and classifier; 85:15 clean/corrupt training distribution
- Adapter parameters: {report['parameters']['adapter_trainable']:,} ({100 * report['parameters']['adapter_fraction']:.2f}% of backbone)

## 3. Clean-Path Equivalence

- Status: {report['clean_equivalence']['status']}
- Maximum absolute logit difference: {report['clean_equivalence']['max_abs_diff']:.8g}
- Maximum clean gate: {report['clean_equivalence']['gate_max']:.8g}

## 4. Main Results

| Group | Clean OA | Random-30 | Contiguous-20 | Seen mean | Unseen mean | AA | Macro-F1 | C11 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## 5. Pareto Frontier Comparison

- Adapter vs Clean: ΔClean {100 * versus_clean['delta_clean_oa']:.2f} pp; ΔSeen {100 * versus_clean['delta_seen_mean_oa']:.2f} pp; ΔUnseen {100 * versus_clean['delta_unseen_mean_oa']:.2f} pp.
- Adapter vs Mixed: ΔClean {100 * versus_mixed['delta_clean_oa']:.2f} pp; ΔSeen {100 * versus_mixed['delta_seen_mean_oa']:.2f} pp; ΔUnseen {100 * versus_mixed['delta_unseen_mean_oa']:.2f} pp.

## 6. Adapter Diagnostics

Full clean, Random-30, Contiguous-20, and unseen gate/residual statistics are retained in the JSON report.

## 7. Decision

**{report['decision']}**
"""
    (report_dir / f"{stem}.md").write_text(markdown, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--clean-checkpoint", type=Path, required=True)
    parser.add_argument("--mixed-checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=20260912)
    parser.add_argument("--steps", nargs="+", type=int, default=[100, 200, 400])
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--bottleneck-dim", type=int, default=16)
    parser.add_argument("--descriptor-mode", choices=("mask_wavelength", "mask_only"), default="mask_wavelength")
    parser.add_argument("--equivalence-samples", type=int, default=32)
    parser.add_argument("--equivalence-only", action="store_true")
    parser.add_argument("--report-dir", type=Path, default=resolve_asset_path(PROJECT_ROOT / "reports"))
    parser.add_argument(
        "--split-file",
        type=Path,
        help="Use a preregistered saved split instead of constructing a random-pixel split.",
    )
    args = parser.parse_args()
    steps = sorted(set(args.steps))
    if not steps or steps[0] < 1:
        parser.error("Steps must be positive")
    if not args.equivalence_only and args.mixed_checkpoint is None:
        parser.error("--mixed-checkpoint is required for the screen")
    if args.equivalence_samples < 32:
        parser.error("--equivalence-samples must be at least 32")
    if not torch.cuda.is_available():
        raise RuntimeError("The released CenterMamba selective scan requires CUDA")

    config = load_yaml(args.config.resolve())
    data = load_yaml(resolve_asset_path(PROJECT_ROOT / config["dataset_config"]))
    seed_everything(args.seed)
    split_override = None
    split_metadata = None
    if args.split_file is not None:
        split_override, split_metadata = load_split(args.split_file.resolve())
        split_dataset = split_metadata.get("dataset")
        if split_dataset is not None and split_dataset != data["name"]:
            raise ValueError(
                f"Split dataset mismatch: expected {data['name']}, got {split_dataset}"
            )
    scene, split, mean, std, train, training_set, evaluation_sets = make_datasets(
        config, data, args.seed, split_override=split_override
    )
    device = torch.device("cuda")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = resolve_asset_path(PROJECT_ROOT / "runs") / "conditional_missingness_adapter" / data["name"] / str(args.seed) / timestamp
    output.mkdir(parents=True, exist_ok=False)
    split_sha256 = save_split(
        output / "split.npz",
        split,
        {
            "training_seed": args.seed,
            "source_split": str(args.split_file.resolve()) if args.split_file else None,
            "source_metadata": split_metadata,
        },
    )
    audit = audit_scene(scene, split, data["num_classes"], config["patch_size"], mean, std)
    audit["split_sha256"] = split_sha256
    write_json(output / "audit.json", audit)

    backbone, clean_payload = load_legacy_checkpoint(
        args.clean_checkpoint.resolve(),
        in_features=scene.cube.shape[-1],
        hidden_dim=args.hidden_dim,
        num_classes=data["num_classes"],
        expected_split_sha256=split_sha256,
        device=device,
    )
    model = ConditionalMissingnessAdapter(
        backbone,
        feature_dim=args.hidden_dim,
        bottleneck_dim=args.bottleneck_dim,
        include_wavelength=args.descriptor_mode == "mask_wavelength",
    ).to(device)
    backbone_parameters = sum(parameter.numel() for parameter in model.backbone.parameters())
    adapter_parameters = model.trainable_parameter_count()
    parameter_report = {
        "backbone": backbone_parameters,
        "adapter_trainable": adapter_parameters,
        "adapter_fraction": adapter_parameters / backbone_parameters,
        "within_five_percent": adapter_parameters <= 0.05 * backbone_parameters,
    }
    if not parameter_report["within_five_percent"]:
        raise ValueError("Adapter exceeds the preregistered 5% parameter budget")

    equivalence = clean_equivalence(
        model,
        train,
        config,
        device,
        args.seed,
        args.equivalence_samples,
    )
    equivalence.update(
        {
            "seed": args.seed,
            "checkpoint": str(args.clean_checkpoint.resolve()),
            "split_sha256": split_sha256,
            "descriptor_mode": args.descriptor_mode,
        }
    )
    args.report_dir.mkdir(parents=True, exist_ok=True)
    descriptor_suffix = "" if args.descriptor_mode == "mask_wavelength" else "_mask_only"
    dataset_suffix = "" if data["name"] == "whu_hi_hanchuan" else f"_{data['scene_id'].lower()}"
    seed_suffix = "" if args.seed == 20260912 else f"_{args.seed}"
    equivalence_stem = (
        f"conditional_missingness_adapter{descriptor_suffix}{dataset_suffix}_clean_equivalence{seed_suffix}"
    )
    screen_stem = (
        f"conditional_missingness_adapter{descriptor_suffix}{dataset_suffix}_screen{seed_suffix}"
    )
    write_equivalence_reports(args.report_dir, equivalence, equivalence_stem)
    write_json(output / "clean_equivalence.json", equivalence)
    print(json.dumps({"clean_equivalence": equivalence}), flush=True)
    if equivalence["status"] != "PASS":
        raise RuntimeError("Clean-path equivalence failed; training is forbidden")
    if args.equivalence_only:
        return

    base_evaluations = {
        name: evaluate_base(model.backbone, dataset, config, device, data["num_classes"], args.seed)
        for name, dataset in evaluation_sets.items()
    }
    mixed_model, mixed_payload = load_legacy_checkpoint(
        args.mixed_checkpoint.resolve(),
        in_features=scene.cube.shape[-1],
        hidden_dim=args.hidden_dim,
        num_classes=data["num_classes"],
        expected_split_sha256=split_sha256,
        device=device,
    )
    mixed_evaluations = {
        name: evaluate_base(mixed_model, dataset, config, device, data["num_classes"], args.seed)
        for name, dataset in evaluation_sets.items()
    }
    del mixed_model
    torch.cuda.empty_cache()

    write_json(output / "config.json", {
        "source": str(args.config.resolve()),
        "seed": args.seed,
        "steps": steps,
        "model": "frozen_legacy_centermamba_conditional_missingness_adapter",
        "descriptor_mode": args.descriptor_mode,
        "descriptor_names": DESCRIPTOR_NAMES,
        "bottleneck_dim": args.bottleneck_dim,
        "clean_checkpoint": str(args.clean_checkpoint.resolve()),
        "clean_checkpoint_step": clean_payload.get("step"),
        "mixed_checkpoint": str(args.mixed_checkpoint.resolve()),
        "mixed_checkpoint_step": mixed_payload.get("step"),
        "training_ratio_units": {"clean": 34, "random_drop_30": 3, "contiguous_drop_20": 3},
        "backbone_frozen": True,
        "classifier_frozen": True,
        "test_metrics_used": False,
        "parameters": parameter_report,
        "split_file": str(args.split_file.resolve()) if args.split_file else None,
        "split_metadata": split_metadata,
    })

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config["train"]["learning_rate"],
        weight_decay=config["train"]["weight_decay"],
    )
    loader = make_loader(training_set, config, shuffle=True, seed=args.seed)
    iterator = iter(loader)
    records = []
    total_loss_sum = corrupt_loss_sum = 0.0
    total_count = corrupt_count = 0
    for step in range(1, steps[-1] + 1):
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
            raise FloatingPointError(f"Non-finite loss at step {step}")
        loss.backward()
        optimizer.step()
        is_corrupt = ~mask.all(dim=1)
        total_loss_sum += float(sample_losses.detach().sum())
        total_count += len(y)
        if torch.any(is_corrupt):
            corrupt_loss_sum += float(sample_losses.detach()[is_corrupt].sum())
            corrupt_count += int(is_corrupt.sum())
        if step % 25 == 0:
            print(json.dumps({
                "step": step,
                "target": steps[-1],
                "train_loss_all": total_loss_sum / total_count,
                "train_loss_corrupt": corrupt_loss_sum / corrupt_count if corrupt_count else None,
                "corrupt_samples": corrupt_count,
            }), flush=True)
        if step in steps:
            evaluations = {
                name: evaluate_adapter(model, dataset, config, device, data["num_classes"], args.seed)
                for name, dataset in evaluation_sets.items()
            }
            record = {
                "step": step,
                "training_mean_loss": total_loss_sum / total_count,
                "training_corrupt_mean_loss": corrupt_loss_sum / corrupt_count if corrupt_count else None,
                "training_samples": total_count,
                "training_corrupt_samples": corrupt_count,
                "evaluations": evaluations,
            }
            records.append(record)
            torch.save(
                {
                    "model": model.state_dict(),
                    "step": step,
                    "split_sha256": split_sha256,
                    "descriptor_mode": args.descriptor_mode,
                },
                output / f"conditional_adapter_{args.descriptor_mode}_{step}.pt",
            )
            history = {
                "status": "running",
                "output": str(output),
                "split_sha256": split_sha256,
                "b0_clean": base_evaluations,
                "b1_mixed_85_15": mixed_evaluations,
                "b2_adapter": {"checkpoints": records},
            }
            write_json(output / "history.json", history)
            print(json.dumps({"checkpoint": record}), flush=True)
            total_loss_sum = corrupt_loss_sum = 0.0
            total_count = corrupt_count = 0

    history["status"] = "completed"
    write_json(output / "history.json", history)
    b0 = summarized_metrics(base_evaluations)
    b1 = summarized_metrics(mixed_evaluations)
    b2 = summarized_metrics(records[-1]["evaluations"])
    decision, reason = decide(b0, b1, b2, equivalence)
    report = {
        "status": "completed",
        "decision": decision,
        "reason": reason,
        "dataset": data["name"],
        "scene_id": data["scene_id"],
        "split": {
            "protocol": (
                split_metadata.get("protocol", config["split"]["protocol"])
                if split_metadata is not None
                else config["split"]["protocol"]
            ),
            "train_per_class": config["split"]["train_per_class"],
            "val_per_class": config["split"]["val_per_class"],
            "test_per_class": config["split"]["test_per_class"],
            "source_seed": split_metadata.get("seed") if split_metadata is not None else args.seed,
            "chebyshev_buffer": (
                split_metadata.get("chebyshev_buffer") if split_metadata is not None else None
            ),
        },
        "seed": args.seed,
        "step": steps[-1],
        "output": str(output),
        "test_metrics_used": False,
        "parameters": parameter_report,
        "clean_equivalence": equivalence,
        "summary": {
            "B0_clean": b0,
            "B1_mixed_85_15": b1,
            "B2_adapter": b2,
        },
        "deltas": {
            "adapter_vs_clean": paired_deltas(b2, b0),
            "adapter_vs_mixed": paired_deltas(b2, b1),
        },
        "b2_checkpoints": records,
    }
    write_screen_reports(args.report_dir, report, screen_stem)
    write_json(output / "screen_report.json", report)
    print(json.dumps({"status": "completed", "decision": decision, "output": str(output)}), flush=True)


if __name__ == "__main__":
    main()
