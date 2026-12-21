"""Validation-only audit and convergence study of the reference classifier."""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import maximum_filter
from torch.utils.data import ConcatDataset, Subset

from run_phase10_sensor_response import (
    PROJECT_ROOT, EnviScene, HyperspectralPatchDataset, LambdaSpectralClassifier,
    SpectralCorruptionDataset, classification_metrics, compute_band_statistics,
    load_yaml, make_loader, make_stratified_split, move_view, save_split,
    seed_everything,
)


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


@torch.no_grad()
def measure(model, dataset, config, device, classes, seed):
    model.eval()
    truth, prediction = [], []
    loss_sum, count = 0.0, 0
    for batch in make_loader(dataset, config, shuffle=False, seed=seed):
        x, wavelength, mask, y = move_view(batch, device)
        logits = model(x, wavelength, mask)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite evaluation logits")
        loss_sum += float(torch.nn.functional.cross_entropy(logits, y, reduction="sum"))
        count += len(y)
        truth.append(y.cpu().numpy())
        prediction.append(logits.argmax(-1).cpu().numpy())
    return {**classification_metrics(np.concatenate(truth), np.concatenate(prediction), classes),
            "loss": loss_sum / count, "samples": count}


def audit_scene(scene, split, classes, patch_size, mean, std):
    ids = np.unique(scene.labels)
    if not np.array_equal(ids[ids > 0], np.arange(1, classes + 1)):
        raise ValueError(f"Unexpected class IDs: {ids}")
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()):
        raise ValueError("Invalid training normalization")
    coordinates = {name: set(map(tuple, points)) for name, points in split.items()}
    duplicate_counts = {
        name: int(len(points) - len(coordinates[name])) for name, points in split.items()
    }
    if any(duplicate_counts.values()):
        raise ValueError(f"Duplicate centers inside split: {duplicate_counts}")
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if not coordinates[left].isdisjoint(coordinates[right]):
            raise ValueError(f"Overlapping center pixels: {left}, {right}")
    train_mask = np.zeros(scene.labels.shape, dtype=np.uint8)
    train_mask[tuple(split["train"].T)] = 1
    # Two patches of radius r intersect if center Chebyshev distance <= 2r.
    overlap = maximum_filter(train_mask, size=2 * patch_size - 1, mode="constant")
    populations = np.bincount(scene.labels.astype(np.int64).ravel(), minlength=classes + 1)[1:]
    counts = {name: np.bincount(scene.labels[tuple(points.T)].astype(np.int64),
                              minlength=classes + 1)[1:].tolist()
              for name, points in split.items()}
    wavelength = np.asarray(scene.wavelength_nm, dtype=np.float64)
    if wavelength.ndim != 1 or len(wavelength) != scene.cube.shape[-1]:
        raise ValueError("Wavelength vector does not match cube bands")
    if not np.isfinite(wavelength).all() or not np.all(np.diff(wavelength) > 0):
        raise ValueError("Wavelength vector must be finite and strictly increasing")
    return {
        "class_ids": ids.tolist(), "cube_shape": list(scene.cube.shape),
        "population_per_class": populations.tolist(), "split_counts_per_class": counts,
        "center_splits_disjoint": True, "center_overlap_count": 0,
        "duplicate_count_per_split": duplicate_counts,
        "normalization_source": "training_centers_only",
        "normalization_finite": True, "normalization_non_finite_count": 0,
        "std_min": float(std.min()), "std_max": float(std.max()),
        "num_bands": int(scene.cube.shape[-1]),
        "wavelength_count": int(len(wavelength)),
        "wavelength_strictly_increasing": True,
        "wavelength_min_nm": float(wavelength.min()),
        "wavelength_max_nm": float(wavelength.max()),
        "wavelength_min_step_nm": float(np.diff(wavelength).min()),
        "wavelength_max_step_nm": float(np.diff(wavelength).max()),
        "patch_overlap_fraction_with_train": {
            name: float(overlap[tuple(split[name].T)].mean()) for name in ("val", "test")},
        "note": "Random pixel split; patch overlap is context sharing, not duplicate center labels. "
                "This protocol does not establish spatially independent generalization.",
    }


def audit_corruption_operators(dataset, specs, seed):
    original = dataset[0]
    canonical_wavelength = original["wavelength_nm"].float()
    results = {}
    for spec in specs:
        corrupted = SpectralCorruptionDataset(
            dataset,
            corruption=spec["type"],
            severity=spec["severity"],
            seed=seed,
        )[0]
        kept_wavelength = corrupted["wavelength_nm"].float()
        positions = torch.searchsorted(canonical_wavelength, kept_wavelength)
        synchronized = (
            bool(torch.all(positions < len(canonical_wavelength)))
            and bool(torch.allclose(canonical_wavelength.index_select(0, positions), kept_wavelength))
            and bool(torch.equal(original["x"].index_select(0, positions), corrupted["x"]))
        )
        kept = positions.cpu().numpy()
        dropped = np.setdiff1d(np.arange(len(canonical_wavelength)), kept)
        if spec["type"] == "random_drop":
            expected_kept = max(8, int(round(len(canonical_wavelength) * (1.0 - spec["severity"]))))
            pattern_valid = len(kept) == expected_kept
        else:
            pattern_valid = len(dropped) > 0 and bool(np.all(np.diff(dropped) == 1))
        if not synchronized or not pattern_valid or not bool(torch.all(kept_wavelength[1:] > kept_wavelength[:-1])):
            raise ValueError(f"Corruption audit failed for {spec['name']}")
        results[spec["name"]] = {
            "type": spec["type"],
            "severity": float(spec["severity"]),
            "seed": int(seed),
            "sample_id": original["sample_id"],
            "original_band_count": int(len(canonical_wavelength)),
            "kept_band_count": int(len(kept)),
            "actual_drop_fraction": float(len(dropped) / len(canonical_wavelength)),
            "dropped_indices": dropped.tolist(),
            "kept_indices": kept.tolist(),
            "largest_wavelength_gap_nm": float(torch.diff(kept_wavelength).max()),
            "values_wavelength_mask_synchronized": True,
            "pattern_valid": True,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=["audit", "overfit", "convergence"], default="audit")
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--steps", nargs="+", type=int, default=[400, 1200, 2400])
    parser.add_argument("--regimes", nargs="+", choices=["clean", "phase6_augmented"],
                        default=["clean", "phase6_augmented"])
    parser.add_argument("--overfit-per-class", type=int, default=2)
    args = parser.parse_args()
    steps = sorted(set(args.steps))
    if steps[0] < 1 or args.overfit_per_class < 1:
        parser.error("Steps and per-class counts must be positive")
    config = load_yaml(args.config)
    data = load_yaml(resolve_asset_path(PROJECT_ROOT / config["dataset_config"]))
    seed_everything(args.seed)
    root = resolve_asset_path(PROJECT_ROOT / data["directory"])
    scene = EnviScene.open(root / data["cube_header"], root / data["cube_file"],
                           root / data["label_header"], root / data["label_file"],
                           scene_id=data["scene_id"], sensor_id=data["sensor_id"])
    split = make_stratified_split(scene.labels, seed=args.seed,
                                 **{k: config["split"][k] for k in
                                    ("train_per_class", "val_per_class", "test_per_class")})
    mean, std = compute_band_statistics(scene.cube, split["train"])
    specs = config.get("training_augmentations", config.get("phase6_training_augmentations"))
    audit_train = HyperspectralPatchDataset(
        scene, split["train"], patch_size=config["patch_size"],
        band_mean=mean, band_std=std, split_id=f"diagnostic:{args.seed}:train")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = resolve_asset_path(PROJECT_ROOT / "runs") / "baseline_diagnostic" / data["name"] / args.mode / stamp
    output.mkdir(parents=True, exist_ok=False)
    digest = save_split(output / "split.npz", split, {"seed": args.seed})
    audit = audit_scene(scene, split, data["num_classes"], config["patch_size"], mean, std)
    audit["corruption_operators"] = audit_corruption_operators(audit_train, specs, args.seed)
    audit["split_sha256"] = digest
    write_json(output / "audit.json", audit)
    write_json(output / "config.json", {"source": str(args.config.resolve()), "config": config,
               "seed": args.seed, "steps": steps, "mode": args.mode, "regimes": args.regimes,
               "overfit_per_class": args.overfit_per_class})
    print(json.dumps({"output": str(output), "audit": audit}), flush=True)
    if args.mode == "audit":
        return

    if not torch.cuda.is_available():
        raise RuntimeError("Training diagnostics require a GPU; audit is available on CPU")
    device = torch.device("cuda")
    # No test dataset or test loader is constructed in a diagnostic run.
    train = HyperspectralPatchDataset(scene, split["train"], patch_size=config["patch_size"],
                band_mean=mean, band_std=std, split_id=f"diagnostic:{args.seed}:train")
    val = HyperspectralPatchDataset(scene, split["val"], patch_size=config["patch_size"],
                band_mean=mean, band_std=std, split_id=f"diagnostic:{args.seed}:val")
    def corrupt(dataset, spec):
        return SpectralCorruptionDataset(dataset, corruption=spec["type"],
                                         severity=spec["severity"], seed=args.seed)
    training = {"clean": train, "phase6_augmented": ConcatDataset(
        [train, *[corrupt(train, spec) for spec in specs]])}
    evaluations = {"train_clean": train, "val_clean": val,
                   **{f"val_{s['name']}": corrupt(val, s) for s in specs}}
    regimes = args.regimes
    if args.mode == "overfit":
        labels = scene.labels[tuple(split["train"].T)]
        indices = np.concatenate([np.flatnonzero(labels == c)[:args.overfit_per_class]
                                  for c in range(1, data["num_classes"] + 1)]).tolist()
        tiny = Subset(train, indices)
        training = {"clean": tiny}
        evaluations = {"train_tiny": tiny}
        regimes = ["clean"]
    history = {"status": "running", "scope": "validation_only_reference_model_diagnostic",
               "test_metrics_used": False, "regimes": {}}
    for regime in regimes:
        seed_everything(args.seed)
        model = LambdaSpectralClassifier(
            num_classes=data["num_classes"], **config["model"],
            wavelength_min_nm=float(scene.wavelength_nm.min()),
            wavelength_max_nm=float(scene.wavelength_nm.max()),
            lambda_scale_nm=float(np.median(np.diff(scene.wavelength_nm.astype(np.float64)))),
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["train"]["learning_rate"],
                                     weight_decay=config["train"]["weight_decay"])
        loader = make_loader(training[regime], config, shuffle=True, seed=args.seed)
        iterator = iter(loader)
        records = []
        history["regimes"][regime] = {"parameter_count": sum(p.numel() for p in model.parameters()),
                                      "checkpoints": records}
        running_loss, running_count = 0.0, 0
        for step in range(1, steps[-1] + 1):
            model.train()
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            x, wavelength, mask, y = move_view(batch, device)
            if not torch.isfinite(x).all():
                raise FloatingPointError("Non-finite normalized training patch")
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x, wavelength, mask), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            grad = torch.stack([p.grad.detach().norm() for p in model.parameters()
                                if p.grad is not None]).norm()
            if not torch.isfinite(grad):
                raise FloatingPointError("Non-finite training gradient")
            optimizer.step()
            running_loss += float(loss.detach()) * len(y)
            running_count += len(y)
            if step % 50 == 0 or step in steps:
                print(json.dumps({"regime": regime, "step": step, "target": steps[-1],
                                  "mean_loss_since_checkpoint": running_loss / running_count}), flush=True)
            if step in steps:
                record = {"step": step, "training_mean_loss": running_loss / running_count,
                          "evaluations": {name: measure(model, ds, config, device, data["num_classes"],
                                                        args.seed) for name, ds in evaluations.items()}}
                records.append(record)
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "step": step, "split_sha256": digest}, output / f"{regime}_{step}.pt")
                write_json(output / "history.json", history)
                print(json.dumps({"regime": regime, "checkpoint": record}), flush=True)
                running_loss, running_count = 0.0, 0
    history["status"] = "completed"
    write_json(output / "history.json", history)
    print(json.dumps({"status": "completed", "output": str(output)}), flush=True)


if __name__ == "__main__":
    main()
