from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import ConcatDataset, DataLoader
from tqdm.auto import tqdm


PROJECT_ROOT = workspace_root()
sys.path.insert(0, str(resolve_asset_path(PROJECT_ROOT / "src")))

from lambda_mamba.data.corruptions import SpectralCorruptionDataset  # noqa: E402
from lambda_mamba.data.envi_dataset import (  # noqa: E402
    EnviScene,
    HyperspectralPatchDataset,
    collate_hyperspectral,
    compute_band_statistics,
)
from lambda_mamba.data.sensor_response import (  # noqa: E402
    VirtualSensorDataset,
    build_gaussian_sensor_response,
    compute_response_statistics,
)
from lambda_mamba.data.splits import make_stratified_split, save_split  # noqa: E402
from lambda_mamba.engine.metrics import classification_metrics  # noqa: E402
from lambda_mamba.models.lambda_spectral import LambdaSpectralClassifier  # noqa: E402
from lambda_mamba.utils.reproducibility import seed_everything  # noqa: E402


REGIMES = ("clean", "phase6_augmented", "sensor_realistic_augmented")


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def make_loader(dataset, config: dict, *, shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=int(config["train"]["batch_size"]),
        shuffle=shuffle,
        num_workers=int(config["train"]["num_workers"]),
        collate_fn=collate_hyperspectral,
        generator=generator,
    )


def move_view(batch: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        batch["x"].to(device),
        batch["wavelength_nm"].to(device),
        batch["band_valid_mask"].to(device),
        batch["y"].to(device),
    )


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, num_classes: int) -> dict:
    model.eval()
    truths: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    losses: list[float] = []
    criterion = torch.nn.CrossEntropyLoss()
    for batch in loader:
        x, wavelength, mask, y = move_view(batch, device)
        logits = model(x, wavelength, mask)
        losses.append(float(criterion(logits, y)))
        truths.append(y.cpu().numpy())
        predictions.append(logits.argmax(dim=-1).cpu().numpy())
    result = classification_metrics(np.concatenate(truths), np.concatenate(predictions), num_classes)
    result["loss"] = float(np.mean(losses))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--regimes", nargs="+", choices=REGIMES, default=None)
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--test-per-class", type=int, default=None)
    parser.add_argument("--experiment-suffix", type=str, default="")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_yaml(config_path)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.max_train_steps is not None:
        config["train"]["max_train_steps"] = args.max_train_steps
    if args.test_per_class is not None:
        config["split"]["test_per_class"] = args.test_per_class
    if args.experiment_suffix:
        config["experiment"] = f"{config['experiment']}{args.experiment_suffix}"

    regimes = list(args.regimes or config["training_regimes"])
    dataset_config_path = (resolve_asset_path(PROJECT_ROOT / config["dataset_config"])).resolve()
    dataset_config = load_yaml(dataset_config_path)
    seed = int(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(seed)

    data_root = resolve_asset_path(PROJECT_ROOT / dataset_config["directory"])
    scene = EnviScene.open(
        data_root / dataset_config["cube_header"],
        data_root / dataset_config["cube_file"],
        data_root / dataset_config["label_header"],
        data_root / dataset_config["label_file"],
        scene_id=dataset_config["scene_id"],
        sensor_id=dataset_config["sensor_id"],
    )
    split_config = config["split"]
    split = make_stratified_split(
        scene.labels,
        train_per_class=split_config["train_per_class"],
        val_per_class=split_config["val_per_class"],
        test_per_class=split_config["test_per_class"],
        seed=seed,
    )
    source_mean, source_std = compute_band_statistics(scene.cube, split["train"])
    datasets = {
        name: HyperspectralPatchDataset(
            scene,
            coordinates,
            patch_size=int(config["patch_size"]),
            band_mean=source_mean,
            band_std=source_std,
            split_id=f"{split_config['protocol']}:{seed}:{name}",
        )
        for name, coordinates in split.items()
    }

    def build_virtual(spec: dict, split_name: str) -> VirtualSensorDataset:
        response = build_gaussian_sensor_response(
            scene.wavelength_nm,
            name=str(spec["name"]),
            segments=list(spec["segments"]),
        )
        response_mean, response_std = compute_response_statistics(scene.cube, split["train"], response)
        return VirtualSensorDataset(
            datasets[split_name],
            response=response,
            source_mean=source_mean,
            source_std=source_std,
            response_mean=response_mean,
            response_std=response_std,
        )

    training_corruptions = list(config["phase6_training_augmentations"])
    phase6_training = ConcatDataset(
        [
            datasets["train"],
            *[
                SpectralCorruptionDataset(
                    datasets["train"],
                    corruption=str(spec["type"]),
                    severity=float(spec["severity"]),
                    seed=seed,
                )
                for spec in training_corruptions
            ],
        ]
    )
    train_virtual_specs = list(config["train_virtual_sensors"])
    sensor_training = ConcatDataset(
        [datasets["train"], *[build_virtual(spec, "train") for spec in train_virtual_specs]]
    )
    training_sets = {
        "clean": datasets["train"],
        "phase6_augmented": phase6_training,
        "sensor_realistic_augmented": sensor_training,
    }

    evaluation_sets = {"clean": datasets["test"]}
    for spec in config["generic_evaluation_corruptions"]:
        evaluation_sets[f"{spec['name']}_compact"] = SpectralCorruptionDataset(
            datasets["test"],
            corruption=str(spec["type"]),
            severity=float(spec["severity"]),
            seed=seed,
        )
    for split_name, specs in (
        ("train_sensor", train_virtual_specs),
        ("heldout_sensor", list(config["heldout_virtual_sensors"])),
    ):
        for spec in specs:
            evaluation_sets[f"{split_name}_{spec['name']}"] = build_virtual(spec, "test")

    lambda_scale_nm = float(np.median(np.diff(scene.wavelength_nm.astype(np.float64))))

    def make_model() -> LambdaSpectralClassifier:
        return LambdaSpectralClassifier(
            num_classes=int(dataset_config["num_classes"]),
            variant=str(config["model"]["variant"]),
            wavelength_min_nm=float(scene.wavelength_nm.min()),
            wavelength_max_nm=float(scene.wavelength_nm.max()),
            lambda_scale_nm=lambda_scale_nm,
            d_model=int(config["model"]["d_model"]),
            d_state=int(config["model"]["d_state"]),
            delta_min=float(config["model"]["delta_min"]),
            delta_max=float(config["model"]["delta_max"]),
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_root = resolve_asset_path(PROJECT_ROOT / config["output_root"]) / config["experiment"] / dataset_config["name"] / str(seed) / timestamp
    run_root.mkdir(parents=True, exist_ok=False)
    resolved = {
        **config,
        "training_regimes": regimes,
        "dataset": dataset_config,
        "dataset_config_source": str(dataset_config_path),
        "lambda_scale_nm": lambda_scale_nm,
        "sensor_band_counts": {
            name: len(dataset.response.center_wavelength_nm)
            for name, dataset in evaluation_sets.items()
            if isinstance(dataset, VirtualSensorDataset)
        },
    }
    (run_root / "config_resolved.yaml").write_text(
        yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    split_hash = save_split(run_root / "split.npz", split, {"seed": seed, "protocol": split_config["protocol"]})
    np.savez_compressed(run_root / "normalization.npz", mean=source_mean, std=source_std)

    criterion = torch.nn.CrossEntropyLoss()
    max_steps = int(config["train"]["max_train_steps"])
    summaries: dict[str, dict] = {}
    for regime in regimes:
        print(f"\n=== {regime} ===", flush=True)
        seed_everything(seed)
        model = make_model().to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(config["train"]["learning_rate"]),
            weight_decay=float(config["train"]["weight_decay"]),
        )
        train_loader = make_loader(training_sets[regime], config, shuffle=True, seed=seed)
        progress = tqdm(total=max_steps, desc=regime, unit="step", dynamic_ncols=True)
        step = 0
        last = {"loss": float("nan"), "grad": float("nan")}
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for epoch in range(int(config["train"]["epochs"])):
            model.train()
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                x, wavelength, mask, y = move_view(batch, device)
                logits = model(x, wavelength, mask)
                loss = criterion(logits, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss for {regime} at step {step}")
                loss.backward()
                gradient_norms = [p.grad.detach().float().norm() for p in model.parameters() if p.grad is not None]
                grad_norm = float(torch.stack(gradient_norms).norm())
                if not np.isfinite(grad_norm) or grad_norm <= 0:
                    raise FloatingPointError(f"Invalid gradient norm for {regime}: {grad_norm}")
                optimizer.step()
                step += 1
                last = {"loss": float(loss), "grad": grad_norm}
                progress.update(1)
                progress.set_postfix(epoch=epoch + 1, loss=f"{last['loss']:.4f}")
                if step >= max_steps:
                    break
            if step >= max_steps:
                break
        progress.close()

        evaluations: dict[str, dict] = {}
        for name, dataset in evaluation_sets.items():
            print(f"Evaluating {regime} on {name}...", flush=True)
            evaluations[name] = evaluate(
                model,
                make_loader(dataset, config, shuffle=False, seed=seed),
                device,
                int(dataset_config["num_classes"]),
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        summary = {
            "status": "completed",
            "scope": config["scope"],
            "regime": regime,
            "seed": seed,
            "split_sha256": split_hash,
            "train_steps": step,
            "last_losses": last,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "evaluations": evaluations,
            "elapsed_seconds": time.perf_counter() - start,
            "peak_cuda_memory_mb": torch.cuda.max_memory_allocated() / (1024**2) if device.type == "cuda" else 0.0,
        }
        regime_dir = run_root / regime
        regime_dir.mkdir()
        (regime_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        torch.save({"model": model.state_dict(), "summary": summary}, regime_dir / "last.pt")
        summaries[regime] = summary

    parameter_counts = {name: summary["parameter_count"] for name, summary in summaries.items()}
    if len(set(parameter_counts.values())) != 1:
        raise AssertionError(f"Regimes do not have equal parameter counts: {parameter_counts}")
    (run_root / "summary.json").write_text(
        json.dumps({"scope": config["scope"], "parameter_counts": parameter_counts, "regimes": summaries}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"run_root": str(run_root), "parameter_counts": parameter_counts}, indent=2), flush=True)


if __name__ == "__main__":
    main()
