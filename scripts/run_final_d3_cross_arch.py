"""Final Binary-gate + compact-D3 cross-backbone closure runner.

This script deliberately reuses the sealed B0 checkpoints, splits, preprocessing,
training mixtures, and test-mask protocol.  It trains/evaluates only the final
compact D3 adapter; it does not search gates, descriptors, or hyperparameters.
"""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset

PROJECT_ROOT = workspace_root()
sys.path.insert(0, str(resolve_asset_path(PROJECT_ROOT / "src")))
sys.path.insert(0, str(resolve_asset_path(PROJECT_ROOT / "scripts")))

import evaluate_jprs_fixed_mask_metrics as fixed  # noqa: E402
import evaluate_realistic_degradation_protocol as realistic  # noqa: E402
import evaluate_spectralformer_cma_test as sf_test  # noqa: E402
import run_spectralformer_cma_protocol as sf_train  # noqa: E402
import run_ssrn_formal_protocol as ssrn_train  # noqa: E402
import run_ssrn_test_evaluation as ssrn_test  # noqa: E402
from lambda_mamba.data.corruptions import FixedGridSpectralCorruptionDataset  # noqa: E402
from lambda_mamba.data.envi_dataset import HyperspectralPatchDataset, compute_band_statistics  # noqa: E402
from lambda_mamba.models.conditional_missingness_adapter import (  # noqa: E402
    AdapterDiagnostics,
    compute_missingness_descriptor,
)
from lambda_mamba.models.spectralformer_adapter import SpectralFormerAdapter  # noqa: E402
from lambda_mamba.models.ssrn_adapter import SSRN8Adapter  # noqa: E402
from run_phase10_sensor_response import move_view  # noqa: E402

ARCHES = ("spectralformer", "ssrn8")
SCENES = ("hanchuan", "honghu", "salinas")
FOLDS = (1, 2, 3)
SEEDS = (20260911, 20260912, 20260913)
ROOT = resolve_asset_path(PROJECT_ROOT / "final_evidence/cross_backbone_final_d3")
MASK_PATH = resolve_asset_path(PROJECT_ROOT / "final_evidence/realistic_degradation/realistic_degradation_protocol_manifest.json")


class FinalD3BinaryAdapter(nn.Module):
    """Frozen-backbone residual adapter with D3 and g=I[q>0]."""

    def __init__(self, backbone: nn.Module, feature_dim: int, bottleneck_dim: int = 16):
        super().__init__()
        self.backbone = backbone
        self.feature_dim = int(feature_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.descriptor_dim = 3
        self.adapter = nn.Sequential(
            nn.Linear(self.feature_dim + 3, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, self.feature_dim),
        )
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        self.freeze_base()

    def freeze_base(self):
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        self.adapter.train(mode)
        return self

    def descriptor(self, mask, wavelength):
        raw = compute_missingness_descriptor(mask, wavelength, include_wavelength=False)
        return raw[:, [0, 2, 3]]

    def trainable_parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x, mask, wavelength, return_diagnostics=False):
        d = self.descriptor(mask, wavelength)
        z = self.backbone.forward_features(x)
        raw = self.adapter(torch.cat([z, d.to(z.dtype)], dim=1))
        q = d[:, :1].to(z.dtype)
        gate = (q > 0).to(z.dtype)
        contribution = gate * raw
        logits = self.backbone.classify_features(z + contribution)
        if not return_diagnostics:
            return logits
        return logits, AdapterDiagnostics(
            descriptor=d,
            gate=gate.squeeze(1),
            raw_correction_norm=raw.norm(dim=1),
            adapter_output_norm=contribution.norm(dim=1),
        )


def _seed(seed: int):
    sf_train._seed_everything(seed)


def _write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _source_sf(scene_key, fold, seed):
    entry = sf_train._frozen_b0_entry(scene_key, fold, seed)
    return {"scene_key": scene_key, "fold": fold, "initialization_seed": seed, **entry}


def _ssrn_records():
    payload = json.loads((resolve_asset_path(PROJECT_ROOT / ssrn_train.FROZEN_PATH)).read_text(encoding="utf-8"))
    return {(r["scene_key"], int(r["fold"]), int(r["initialization_seed"])): r for r in payload["records"]}


def _source_ssrn(scene_key, fold, seed):
    return _ssrn_records()[(scene_key, fold, seed)]


def _datasets(arch, source, for_test=False):
    scene_key = source["scene_key"]
    module = sf_train if arch == "spectralformer" else ssrn_train
    # SpectralFormer's loader accepts a config-relative path, whereas the
    # frozen SSRN protocol loader accepts the scene key and resolves its own
    # SCENE_CONFIGS mapping.  Passing the SSRN path back into that mapping
    # caused a KeyError before any training unit was started.
    scene_arg = module.SCENE_CONFIGS[scene_key] if arch == "spectralformer" else scene_key
    config, scene = module._load_scene(scene_arg)
    split_path = resolve_asset_path(PROJECT_ROOT / source["split_path"])
    expected = source["split_sha256"]
    if for_test:
        split = (sf_test._load_train_test_split if arch == "spectralformer" else ssrn_test._load_train_test_split)(split_path, expected)
    else:
        split = (sf_train._load_train_val_split if arch == "spectralformer" else ssrn_train._load_train_val_only)(split_path, expected)[0]
    mean, std = compute_band_statistics(scene.cube, split["train"])
    patch = 11 if arch == "spectralformer" else ssrn_train.PATCH_SIZE
    train = HyperspectralPatchDataset(scene, split["train"], patch_size=patch, band_mean=mean, band_std=std,
                                      split_id=f"final-d3:{arch}:{scene_key}:train")
    selected = split["test"] if for_test else split["val"]
    selected_ds = HyperspectralPatchDataset(scene, selected, patch_size=patch, band_mean=mean, band_std=std,
                                            split_id=f"final-d3:{arch}:{scene_key}:{'test' if for_test else 'val'}")
    return config, scene, train, selected_ds


def _build_backbone(arch, scene, config):
    if arch == "spectralformer":
        return sf_train._build_backbone(scene, config)
    return SSRN8Adapter(num_bands=int(scene.cube.shape[-1]), num_classes=int(config["num_classes"]),
                        patch_size=ssrn_train.PATCH_SIZE, dropout=0.5)


def _b0_path(arch, source):
    return resolve_asset_path(PROJECT_ROOT / (source["checkpoint_path"] if arch == "spectralformer" else source["b0_checkpoint_path"]))


def _run_dir(arch, source):
    return resolve_asset_path(ROOT / arch) / "runs" / source["scene_key"] / f"fold_{source['fold']}" / f"init_{source['initialization_seed']}"


def _ckpt(arch, source):
    return _run_dir(arch, source) / f"{arch}_d3_binary_400.pt"


def _train_one(arch, source, device):
    ckpt = _ckpt(arch, source)
    if ckpt.exists():
        return {"status": "RESUME_COMPLETE", "checkpoint": str(ckpt)}
    config, scene, train, _ = _datasets(arch, source, for_test=False)
    random_train = FixedGridSpectralCorruptionDataset(train, corruption="random_drop", severity=0.30,
                                                        seed=int(source["initialization_seed"]))
    contiguous_train = FixedGridSpectralCorruptionDataset(train, corruption="contiguous_drop", severity=0.20,
                                                           seed=int(source["initialization_seed"]))
    training_set = ConcatDataset([train] * 34 + [random_train] * 3 + [contiguous_train] * 3)
    _seed(int(source["initialization_seed"]))
    backbone = _build_backbone(arch, scene, config).to(device)
    payload = torch.load(_b0_path(arch, source), map_location="cpu")
    backbone.load_state_dict(payload["model"], strict=True)
    feature_dim = 64 if arch == "spectralformer" else 24
    model = FinalD3BinaryAdapter(backbone, feature_dim=feature_dim).to(device)
    expected_params = 2176 if feature_dim == 64 else 856
    if model.trainable_parameter_count() != expected_params:
        raise ValueError((arch, model.trainable_parameter_count(), expected_params))
    opt_cfg = sf_train.CMA_OPTIMIZATION if arch == "spectralformer" else ssrn_train.CMA_OPTIMIZATION
    loader = fixed.DataLoader(training_set, batch_size=opt_cfg["batch_size"], shuffle=True, num_workers=0,
                              pin_memory=True, generator=torch.Generator().manual_seed(int(source["initialization_seed"])),
                              drop_last=False, collate_fn=fixed.collate_hyperspectral)
    iterator = iter(loader)
    for step in range(1, int(opt_cfg["steps"]) + 1):
        model.train()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        x, wavelength, mask, y = move_view(batch, device)
        opt = getattr(_train_one, "_opt", None)
        if step == 1:
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=opt_cfg["learning_rate"], weight_decay=opt_cfg["weight_decay"])
            _train_one._opt = opt
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x, mask, wavelength), y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at {arch} step {step}")
        loss.backward()
        opt.step()
    if hasattr(_train_one, "_opt"):
        delattr(_train_one, "_opt")
    _run_dir(arch, source).mkdir(parents=True, exist_ok=True)
    torch.save({"arch": arch, "scene_key": source["scene_key"], "fold": source["fold"],
                "initialization_seed": source["initialization_seed"], "step": int(opt_cfg["steps"]),
                "descriptor": "[q,s-/B,r-/B]", "gate": "I[q>0]", "bottleneck": 16,
                "b0_checkpoint": str(_b0_path(arch, source).relative_to(PROJECT_ROOT)),
                "model": model.state_dict()}, ckpt)
    return {"status": "COMPLETE", "checkpoint": str(ckpt)}


def train(arch, max_units=None):
    device = torch.device("cuda")
    sources = [_source_sf(s, f, i) if arch == "spectralformer" else _source_ssrn(s, f, i)
               for s in SCENES for f in FOLDS for i in SEEDS]
    for index, source in enumerate(sources):
        result = _train_one(arch, source, device)
        print(json.dumps({"event": "train_unit", "arch": arch, "index": index + 1, "total": 27, **result}), flush=True)
        if max_units is not None and index + 1 >= max_units:
            break


def _load_final_model(arch, source, scene, config, device):
    backbone = _build_backbone(arch, scene, config).to(device)
    payload = torch.load(_b0_path(arch, source), map_location="cpu")
    backbone.load_state_dict(payload["model"], strict=True)
    model = FinalD3BinaryAdapter(backbone, feature_dim=64 if arch == "spectralformer" else 24).to(device)
    final_payload = torch.load(_ckpt(arch, source), map_location="cpu")
    model.load_state_dict(final_payload["model"], strict=True)
    return model


def _evaluate_one(arch, source, device):
    out = resolve_asset_path(ROOT / arch) / "evaluation" / source["scene_key"] / f"fold_{source['fold']}" / f"init_{source['initialization_seed']}.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    config, scene, _, test_ds = _datasets(arch, source, for_test=True)
    model = _load_final_model(arch, source, scene, config, device)
    classes = int(config["num_classes"])
    records = []
    b0, cma, audit = fixed._eval_pair(model, test_ds, device, classes, clean=True)
    records.append({"domain": "clean", "family": "clean", "condition": "clean", "b0": b0, "cma": cma, "delta_oa": cma["oa"] - b0["oa"]})
    for name, (kind, severity, family) in fixed.CONTROLLED.items():
        ds = FixedGridSpectralCorruptionDataset(test_ds, corruption=kind, severity=severity, seed=int(source["initialization_seed"]))
        b0m, cm, _ = fixed._eval_pair(model, ds, device, classes, clean=False)
        records.append({"domain": "controlled", "family": family, "condition": name, "b0": b0m, "cma": cm, "delta_oa": cm["oa"] - b0m["oa"]})
    _, masks = realistic.validate_protocol(MASK_PATH)
    for (scene_key, condition), spec in sorted(masks.items()):
        if scene_key != source["scene_key"]:
            continue
        ds = realistic.FixedWavelengthMaskDataset(test_ds, spec["masked_band_indices_0_based"], condition)
        b0m, cm, _ = fixed._eval_pair(model, ds, device, classes, clean=False)
        records.append({"domain": "realistic", "family": realistic.analysis_family(spec), "condition": condition,
                        "b0": b0m, "cma": cm, "delta_oa": cm["oa"] - b0m["oa"],
                        "actual_missing_ratio": spec["actual_missing_ratio"]})
    payload = {"arch": arch, "scene_key": source["scene_key"], "fold": source["fold"],
               "initialization_seed": source["initialization_seed"], "clean_audit": audit, "records": records}
    _write_json(out, payload)
    del model
    torch.cuda.empty_cache()
    return payload


def evaluate(arch, max_units=None):
    # The sealed evaluator's worker count is suitable for interactive runs,
    # but the long 27-unit closure can exhaust the managed job's file-descriptor
    # limit when each unit creates several short-lived loaders.  Keep the
    # protocol and batches identical while using the main process only.
    fixed.NUM_WORKERS = 0
    device = torch.device("cuda")
    sources = [_source_sf(s, f, i) if arch == "spectralformer" else _source_ssrn(s, f, i)
               for s in SCENES for f in FOLDS for i in SEEDS]
    for index, source in enumerate(sources):
        payload = _evaluate_one(arch, source, device)
        print(json.dumps({"event": "eval_unit", "arch": arch, "index": index + 1, "total": 27,
                          "exact": payload["clean_audit"]["exact_equivalence"]}), flush=True)
        if max_units is not None and index + 1 >= max_units:
            break


def aggregate(arch):
    paths = sorted((resolve_asset_path(ROOT / arch) / "evaluation").glob("*/fold_*/init_*.json"))
    if len(paths) != 27:
        raise RuntimeError(f"{arch}: expected 27 evaluation files, found {len(paths)}")
    raw = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    scene_rows = []
    for r in raw:
        for c in r["records"]:
            if c["domain"] == "clean":
                continue
            scene_rows.append({"arch": arch, "scene": r["scene_key"], "fold": r["fold"],
                               "initialization_seed": r["initialization_seed"], "domain": c["domain"],
                               "family": c["family"], "condition": c["condition"],
                               "b0_oa": c["b0"]["oa"], "cma_oa": c["cma"]["oa"],
                               "delta_oa": c["delta_oa"]})
    out_dir = resolve_asset_path(ROOT / arch) / "results"; out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "raw_results.csv").open("w", newline="") as f:
        fields=list(scene_rows[0]); w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(scene_rows)
    audit=[]
    for r in raw:
        a=r["clean_audit"]; audit.append({"backbone": arch, "scene": r["scene_key"], "fold": r["fold"], "initialization": r["initialization_seed"],
                                           "clean_prediction_mismatch": a["prediction_mismatches"], "max_clean_logit_diff": a["max_clean_logit_difference"],
                                           "max_clean_gate": a["clean_gate_max"], "max_gated_compensation_norm": a["gated_adapter_output_norm_max"],
                                           "exact_pass": a["exact_equivalence"]})
    with (out_dir / "clean_audit.csv").open("w", newline="") as f:
        fields=list(audit[0]); w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(audit)
    groups=[("seen", lambda x:x["domain"]=="controlled" and x["family"]=="seen"),
            ("unseen_severity", lambda x:x["domain"]=="controlled" and x["family"]=="unseen_severity"),
            ("held_out_families", lambda x:x["domain"]=="realistic")]
    summary=[]
    for name,pred in groups:
        vals=[]
        for scene in SCENES:
            sub=[x for x in scene_rows if x["scene"]==scene and pred(x)]
            vals.append(float(np.mean([x["delta_oa"] for x in sub])))
        summary.append({"backbone": arch, "condition_group": name, "delta_oa": float(np.mean(vals)),
                        "scene_hanchuan": vals[0], "scene_honghu": vals[1], "scene_salinas": vals[2],
                        "positive_scenes": int(sum(v>0 for v in vals)), "exact_audit": f"{sum(bool(x['exact_pass']) for x in audit)}/27"})
    with (out_dir / "summary.csv").open("w", newline="") as f:
        fields=list(summary[0]); w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(summary)
    print(json.dumps({"status":"AGGREGATED","arch":arch,"exact_audit":f"{sum(bool(x['exact_pass']) for x in audit)}/27","summary":str(out_dir/"summary.csv")}, indent=2))


def main():
    p=argparse.ArgumentParser(); p.add_argument("--arch", choices=ARCHES, required=True); p.add_argument("--mode", choices=("train","evaluate","aggregate"), required=True); p.add_argument("--max-units", type=int)
    a=p.parse_args()
    if a.mode == "train": train(a.arch, a.max_units)
    elif a.mode == "evaluate": evaluate(a.arch, a.max_units)
    else: aggregate(a.arch)


if __name__ == "__main__":
    main()
