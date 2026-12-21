"""Matched Binary-gate D8 versus D3 descriptor experiment.

This runner reuses the frozen Binary/D8 checkpoints and trains only the
compact D3 descriptor arm.  It never changes the sealed gate-ablation or
realistic-degradation artifacts.
"""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any

import numpy as np
import torch
from torch import nn

import evaluate_jprs_fixed_mask_metrics as fixed
import evaluate_realistic_degradation_protocol as realistic
import run_final_model_confirmation_training as original
from lambda_mamba.data.splits import load_split
from lambda_mamba.models.conditional_missingness_adapter import (
    AdapterDiagnostics,
    compute_missingness_descriptor,
)
from run_conditional_missingness_adapter import load_legacy_checkpoint, make_datasets
from run_phase10_sensor_response import load_yaml, make_loader, move_view, seed_everything


PROJECT_ROOT = workspace_root()
ROOT = resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/descriptor_binary_v1")
RESULTS = resolve_asset_path(ROOT / "results")
STEP = 4800
VARIANTS = ("d8", "d3")
BOOTSTRAP_SEED = 20260924
BOOTSTRAP_RESAMPLES = 10000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def canonical(x: Any) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any, overwrite=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


class BinaryDescriptorAdapter(nn.Module):
    def __init__(self, backbone: nn.Module, descriptor_mode: str, feature_dim=64, bottleneck_dim=16):
        super().__init__()
        if descriptor_mode not in VARIANTS:
            raise ValueError(descriptor_mode)
        self.backbone = backbone
        self.descriptor_mode = descriptor_mode
        self.feature_dim = feature_dim
        self.bottleneck_dim = bottleneck_dim
        self.descriptor_dim = 8 if descriptor_mode == "d8" else 3
        self.adapter = nn.Sequential(
            nn.Linear(feature_dim + self.descriptor_dim, bottleneck_dim), nn.GELU(), nn.Linear(bottleneck_dim, feature_dim)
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
        if self.descriptor_mode == "d8":
            return raw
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
        return logits, AdapterDiagnostics(d, gate.squeeze(1), raw.norm(dim=1), contribution.norm(dim=1))


def sources():
    # Reuse the already sealed gate-decomposition source inventory instead of
    # recomputing expensive hashes for every invocation.  The inventory itself
    # is immutable and was created from the same 27 matched CenterMamba units.
    inv = resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/gate_decomposition_v1/gate_decomposition_training_manifest.json")
    payload = read(inv)
    result = []
    for item in payload["sources"]:
        files = item["files"]
        paths = {name: resolve_asset_path(spec["path"]) for name, spec in files.items()}
        result.append({
            "key": {"scene": item["scene"], "fold": item["fold"], "initialization": int(item["initialization"]), "fold_seed": int(item["fold_seed"])},
            "split_sha256": item["split_sha256"],
            "config_path": paths["config_path"],
            "data_path": paths["data_path"],
            "split_path": paths["split_path"],
            "clean_checkpoint": paths["clean_checkpoint"],
            "mixed_checkpoint": paths["mixed_checkpoint"],
            "adapter_checkpoint": paths["adapter_checkpoint"],
            "screen_path": paths["screen_path"],
            "run_config_path": paths["run_config_path"],
        })
    if len(result) != 27:
        raise ValueError(f"Expected 27 sealed source records, found {len(result)}")
    return result


def ensure_source(source):
    if "data" not in source:
        source["data"] = load_yaml(source["data_path"])
    if "split" not in source:
        source["split"], _ = load_split(source["split_path"], expected_digest=source["split_sha256"])
    return source


def unit_id(source):
    k = source["key"]
    return f"{k['scene']}__{k['fold']}__init_{k['initialization']}"


def unit_dir(variant, source):
    k = source["key"]
    return resolve_asset_path(ROOT / "runs") / variant / str(k["scene"]) / str(k["fold"]) / f"init_{k['initialization']}"


def checkpoint_path(variant, source):
    return unit_dir(variant, source) / f"descriptor_{variant}_binary_{STEP}.pt"


def model_for(variant, source, clean, device):
    classes = int(source["data"]["num_classes"])
    backbone, b0 = load_legacy_checkpoint(source["clean_checkpoint"], in_features=int(clean[0]["x"].shape[0]), hidden_dim=64, num_classes=classes, expected_split_sha256=source["split_sha256"], device=device)
    if int(b0.get("step", -1)) != STEP:
        raise ValueError("B0 step drift")
    model = BinaryDescriptorAdapter(backbone, variant).to(device)
    if variant == "d8":
        payload_path = resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/gate_decomposition_v1/runs/binary") / str(source["key"]["scene"]) / str(source["key"]["fold"]) / f"init_{source['key']['initialization']}" / "gate_binary_mask_only_4800.pt"
    else:
        payload_path = checkpoint_path(variant, source)
    payload = torch.load(payload_path, map_location="cpu")
    if payload.get("step") != STEP or payload.get("split_sha256") != source["split_sha256"]:
        raise ValueError(f"checkpoint metadata drift: {payload_path}")
    if variant == "d8":
        # The reused Binary checkpoint was serialized from the common
        # gate-decomposition schema and therefore also contains an inactive
        # gate MLP.  The final Binary descriptor model intentionally has no
        # learned gate parameters; only the adapter weights are loaded.
        state = {k: v for k, v in payload["model"].items() if k.startswith("adapter.") or k.startswith("backbone.")}
        model.load_state_dict(state, strict=True)
    else:
        model.load_state_dict(payload["model"], strict=True)
    return model


@torch.inference_mode()
def clean_audit(model, clean, config, device, classes, seed):
    model.eval(); n = mism = 0; maxlog = maxgate = maxout = 0.0; sumlog = 0.0
    for batch in make_loader(clean, config, shuffle=False, seed=seed):
        x, w, m, _ = move_view(batch, device)
        base = model.backbone(x)
        out, diag = model(x, m, w, return_diagnostics=True)
        diff = (base - out).abs(); n += len(x)
        mism += int((base.argmax(-1) != out.argmax(-1)).sum().item())
        maxlog = max(maxlog, float(diff.max().item())); sumlog += float(diff.sum().item())
        maxgate = max(maxgate, float(diag.gate.abs().max().item())); maxout = max(maxout, float(diag.adapter_output_norm.abs().max().item()))
    return {"samples": n, "prediction_mismatches": mism, "prediction_mismatch_rate": mism / n, "max_clean_logit_difference": maxlog, "mean_clean_logit_difference": sumlog / (n * classes), "clean_gate_max": maxgate, "gated_adapter_output_norm_max": maxout, "exact_equivalence": mism == 0 and maxlog == 0.0 and maxgate == 0.0 and maxout == 0.0}


def init_protocol():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    ROOT.mkdir(parents=True)
    inventory = read(resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/gate_decomposition_v1/gate_decomposition_training_manifest.json"))["sources"]
    payload = {"status": "SEALED_BEFORE_DESCRIPTOR_TRAINING", "protocol_version": "cma_binary_descriptor_v1", "matrix": {"variants": ["d8", "d3"], "scenes": ["hanchuan", "honghu", "salinas"], "folds_per_scene": 3, "initializations_per_fold": 3, "units_per_variant": 27}, "fixed_gate": "I[q>0]", "descriptor_d8": "[q,q,s-/B,r-/B,0,0,0,0]", "descriptor_d3": "[q,s-/B,r-/B]", "steps": STEP, "training_mixture": {"clean": 0.85, "random_drop_30": 0.075, "contiguous_drop_20": 0.075}, "sources": inventory, "test_access": {"test_dataset_constructed": False, "test_metrics_opened": False}}
    payload["semantic_sha256"] = canonical(payload)
    write_json(resolve_asset_path(ROOT / "descriptor_training_manifest.json"), payload)
    for v in VARIANTS:
        write_json(resolve_asset_path(ROOT / f"training_state_{v}.json"), {"variant": v, "status": "READY_FOR_TRAINING", "completed_units": [], "protocol_semantic_sha256": payload["semantic_sha256"], "test_metrics_used": False})
    print(json.dumps({"status": "SEALED_READY", "semantic_sha256": payload["semantic_sha256"]}, indent=2))


def train(variant, max_units=None):
    payload = read(resolve_asset_path(ROOT / "descriptor_training_manifest.json"))
    sem = payload["semantic_sha256"]
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    state_path = resolve_asset_path(ROOT / f"training_state_{variant}.json"); state = read(state_path); done = set(state["completed_units"])
    completed = 0
    for index, source in enumerate(sources(), 1):
        source = ensure_source(source)
        uid = unit_id(source)
        if uid in done: continue
        if max_units is not None and completed >= max_units: break
        out = unit_dir(variant, source); out.mkdir(parents=True, exist_ok=False)
        k = source["key"]; seed = int(k["initialization"]); config = load_yaml(source["config_path"]); data = load_yaml(source["data_path"]); split, meta = load_split(source["split_path"], expected_digest=source["split_sha256"])
        seed_everything(seed); scene, _, _, _, clean_train, training_set, _ = make_datasets(config, data, seed, split_override=split)
        backbone, b0 = load_legacy_checkpoint(source["clean_checkpoint"], in_features=scene.cube.shape[-1], hidden_dim=64, num_classes=int(data["num_classes"]), expected_split_sha256=source["split_sha256"], device=torch.device("cuda"))
        model = BinaryDescriptorAdapter(backbone, variant).cuda()
        expected = 2256 if variant == "d8" else 2176
        if model.trainable_parameter_count() != expected: raise ValueError((variant, model.trainable_parameter_count(), expected))
        audit_before = clean_audit(model, clean_train, config, torch.device("cuda"), int(data["num_classes"]), seed)
        write_json(out / "training_manifest.json", {"protocol_semantic_sha256": sem, "source": k, "variant": variant, "descriptor": payload["descriptor_d8"] if variant == "d8" else payload["descriptor_d3"], "gate": "I[q>0]", "params": expected, "clean_audit_before": audit_before, "test_metrics_used": False})
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(config["train"]["learning_rate"]), weight_decay=float(config["train"]["weight_decay"]))
        iterator = iter(make_loader(training_set, config, shuffle=True, seed=seed)); loss_sum = count = 0
        with (out / "training_progress.jsonl").open("w", encoding="utf-8") as prog:
            for step in range(1, STEP + 1):
                try: batch = next(iterator)
                except StopIteration: iterator = iter(make_loader(training_set, config, shuffle=True, seed=seed)); batch = next(iterator)
                model.train(); x, w, m, y = move_view(batch, torch.device("cuda")); opt.zero_grad(set_to_none=True); logits = model(x, m, w); losses = torch.nn.functional.cross_entropy(logits, y, reduction="none"); loss = losses.mean()
                if not torch.isfinite(loss): raise FloatingPointError(step)
                loss.backward(); opt.step(); loss_sum += float(losses.detach().sum()); count += len(y)
                if step % 100 == 0 or step == STEP:
                    event = {"step": step, "target_step": STEP, "train_loss": loss_sum / count}; prog.write(json.dumps(event) + "\n"); prog.flush(); print(json.dumps({"event": "training_progress", "variant": variant, "unit": uid, **event}), flush=True)
        audit_after = clean_audit(model, clean_train, config, torch.device("cuda"), int(data["num_classes"]), seed)
        ck = checkpoint_path(variant, source); torch.save({"model": model.state_dict(), "step": STEP, "split_sha256": source["split_sha256"], "descriptor_mode": variant, "descriptor": payload["descriptor_d8"] if variant == "d8" else payload["descriptor_d3"], "gate": "I[q>0]", "protocol_semantic_sha256": sem, "params": expected}, ck)
        write_json(out / "training_complete.json", {"status": "COMPLETE_DESCRIPTOR_TRAINING_NO_TEST_METRICS", "source": k, "variant": variant, "checkpoint_sha256": sha256(ck), "clean_audit_before": audit_before, "clean_audit_after": audit_after, "test_metrics_used": False})
        done.add(uid); state["completed_units"] = sorted(done); state["status"] = "TRAINING_IN_PROGRESS"; write_json(state_path, state, overwrite=True); completed += 1
        print(json.dumps({"event": "unit_complete", "variant": variant, "index": index, "unit": uid}), flush=True)
    if len(done) == 27: state["status"] = "TRAINING_COMPLETE_TEST_NOT_OPENED"; write_json(state_path, state, overwrite=True)
    print(json.dumps({"status": state["status"], "variant": variant, "completed": len(done), "remaining": 27-len(done), "test_metrics_used": False}, indent=2))


def unit_evaluate(variant, source, seeds, masks, device):
    source = ensure_source(source)
    zero, _, _ = fixed.final.center_primary.make_test_datasets(source); clean = zero["clean"]; config = load_yaml(source["config_path"]); data = load_yaml(source["data_path"]); seed = int(source["key"]["initialization"]); fold = int(str(source["key"]["fold"]).rsplit("_", 1)[1]); scene = str(source["key"]["scene"]); classes = int(data["num_classes"]); seed_everything(seed); model = model_for(variant, source, clean, device); audit = clean_audit(model, clean, config, device, classes, seed); records = []
    b0, ad, _ = fixed._eval_pair(model, clean, device, classes, clean=True); records += [{"variant": variant, "scene": scene, "fold": fold, "model_seed": seed, "domain": "clean", "family": "clean", "condition": "clean", "mask_seed": None, "model": "b0", "metrics": b0}, {"variant": variant, "scene": scene, "fold": fold, "model_seed": seed, "domain": "clean", "family": "clean", "condition": "clean", "mask_seed": None, "model": variant, "metrics": ad}]
    for condition, (kind, severity, family) in fixed.CONTROLLED.items():
        ds = fixed.MultiSeedCorruptionDataset(clean, corruption=kind, severity=severity, seeds=seeds); results = fixed._eval_multiseed_pair(model, ds, device, classes, seeds)
        for ms in seeds:
            b0, ad = results[ms]; meta = {"variant": variant, "scene": scene, "fold": fold, "model_seed": seed, "domain": "controlled", "family": family, "condition": condition, "mask_seed": ms}; records += [{**meta, "model": "b0", "metrics": b0}, {**meta, "model": variant, "metrics": ad}]
    for item in realistic.condition_records_for_source(source, masks):
        condition = str(item["degradation_condition"]); ds = realistic.FixedWavelengthMaskDataset(clean, item["masked_band_indices_0_based"], condition); b0, ad, _ = fixed._eval_pair(model, ds, device, classes, clean=False); meta = {"variant": variant, "scene": scene, "fold": fold, "model_seed": seed, "domain": "realistic", "family": realistic.analysis_family(item), "condition": condition, "mask_seed": None}; records += [{**meta, "model": "b0", "metrics": b0}, {**meta, "model": variant, "metrics": ad}]
    del model; torch.cuda.empty_cache(); return {"unit": {"variant": variant, "scene": scene, "fold": fold, "model_seed": seed}, "clean_audit": audit, "records": records}


def evaluate(variant, max_units=None):
    manifest = read(resolve_asset_path(ROOT / "descriptor_training_manifest.json")); masks_payload = read(resolve_asset_path(PROJECT_ROOT / "final_evidence/realistic_degradation/realistic_degradation_protocol_manifest.json"));
    if masks_payload.get("manifest_sha256") != "05e01ba29525f5f0d690a42123bfe4ca9ffa82604b988f92816ec028a3d364bc": raise ValueError("realistic protocol hash drift")
    _, masks = realistic.validate_protocol(resolve_asset_path(PROJECT_ROOT / "final_evidence/realistic_degradation/realistic_degradation_protocol_manifest.json")); seeds = [927639112, 965152041, 1242469985, 174464845, 172390014]; device = torch.device("cuda"); done = 0
    for source in sources():
        source = ensure_source(source)
        path = resolve_asset_path(ROOT / "evaluation") / "units" / variant / str(source["key"]["scene"]) / str(source["key"]["fold"]) / f"model_seed_{source['key']['initialization']}.json"; path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists(): continue
        if max_units is not None and done >= max_units: break
        print(json.dumps({"event": "eval_unit_start", "variant": variant, "unit": unit_id(source)}), flush=True); result = unit_evaluate(variant, source, seeds, masks, device); write_json(path, result); done += 1; print(json.dumps({"event": "eval_unit_complete", "variant": variant, "unit": unit_id(source)}), flush=True)
    print(json.dumps({"status": "EVALUATION_YIELD", "variant": variant, "completed_now": done}, indent=2))


def metric_rows(variant):
    paths = sorted((resolve_asset_path(ROOT / "evaluation") / "units" / variant).glob("*/fold_*/model_seed_*.json"));
    if len(paths) != 27: raise RuntimeError((variant, len(paths)))
    units = [read(p) for p in paths]; out = []
    for u in units:
        rec = u["records"]; idx = {}
        for r in rec:
            key = tuple(r[k] for k in ("scene", "fold", "model_seed", "mask_seed", "domain", "family", "condition")); idx.setdefault(key, {})[r["model"]] = r["metrics"]
        for key, pair in idx.items():
            if set(pair) != {"b0", variant}: raise ValueError("unpaired")
            row = {k: v for k, v in zip(("scene", "fold", "model_seed", "mask_seed", "domain", "family", "condition"), key)}; row["variant"] = variant
            for m in fixed.METRIC_NAMES: row[f"b0_{m}"] = pair["b0"][m]; row[f"variant_{m}"] = pair[variant][m]; row[f"delta_{m}"] = pair[variant][m] - pair["b0"][m]
            out.append(row)
    return out, units


def aggregate():
    all_rows=[]; audits=[]
    for v in VARIANTS:
        rows, units = metric_rows(v); all_rows += rows
        audits += [{"variant": v, **u["unit"], **u["clean_audit"]} for u in units]
    # aggregate each scene/fold/condition after averaging seeds/masks, then equal-scene means
    agg=[]
    for v in VARIANTS:
        rows=[r for r in all_rows if r["variant"]==v and r["condition"]!="clean"]
        keys=sorted({(r["scene"],r["fold"],r["domain"],r["family"],r["condition"]) for r in rows})
        folds=[]
        for key in keys:
            sub=[r for r in rows if tuple(r[k] for k in ("scene","fold","domain","family","condition"))==key]
            x={k:z for k,z in zip(("variant","scene","fold","domain","family","condition"),(v,*key))}; x["paired_replicates"]=len(sub)
            for m in fixed.METRIC_NAMES:
                for p in ("b0","variant","delta"): x[f"{p}_{m}"]=statistics.fmean(float(r[f"{p}_{m}"]) for r in sub)
            folds.append(x)
        scenes=[]
        for key in sorted({(r["domain"],r["family"],r["condition"],r["scene"]) for r in folds}):
            sub=[r for r in folds if tuple(r[k] for k in ("domain","family","condition","scene"))==key]; x={"variant":v,"domain":key[0],"family":key[1],"condition":key[2],"scene":key[3],"folds":len(sub)}
            for m in fixed.METRIC_NAMES:
                for p in ("b0","variant","delta"): x[f"{p}_{m}"]=statistics.fmean(float(r[f"{p}_{m}"]) for r in sub)
            scenes.append(x)
        agg += scenes
    primary=[r for r in agg if r["condition"] in {"seen_aggregate","unseen_severity_aggregate","realistic_overall_aggregate"}]
    summary=[]
    for key in sorted({(r["variant"],r["domain"],r["family"],r["condition"]) for r in primary}):
        sub=[r for r in primary if tuple(r[k] for k in ("variant","domain","family","condition"))==key]; x={k:z for k,z in zip(("variant","domain","family","condition"),key)}; x["independent_scenes"]=len(sub)
        for m in fixed.METRIC_NAMES:
            vals=np.asarray([float(r[f"delta_{m}"]) for r in sub]); rng=np.random.default_rng(BOOTSTRAP_SEED+len(summary)); boot=vals[rng.integers(0,len(vals),size=(BOOTSTRAP_RESAMPLES,len(vals)))].mean(axis=1); x[f"b0_{m}"]=float(np.mean([r[f"b0_{m}"] for r in sub])); x[f"variant_{m}"]=float(np.mean([r[f"variant_{m}"] for r in sub])); x[f"delta_{m}"]=float(vals.mean()); x[f"delta_{m}_ci95_low"]=float(np.quantile(boot,.025)); x[f"delta_{m}_ci95_high"]=float(np.quantile(boot,.975)); x[f"positive_scenes_{m}"]=int((vals>0).sum())
        summary.append(x)
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_csv(RESULTS/"descriptor_ablation_condition_level.csv", agg)
    write_csv(RESULTS/"descriptor_ablation_clean_audit.csv", audits)
    write_csv(RESULTS/"descriptor_ablation_summary.csv", summary)
    write_csv(RESULTS/"descriptor_ablation_raw_pairs.csv", all_rows)
    print(json.dumps({"status":"COMPLETE","summary":str(RESULTS/"descriptor_ablation_summary.csv"),"clean_audits":len(audits)},indent=2))


def write_csv(path, rows):
    if not rows: raise ValueError(path)
    fields=[]
    for r in rows:
        for k in r:
            if k not in fields: fields.append(k)
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


def main():
    p=argparse.ArgumentParser(); a=p.add_mutually_exclusive_group(required=True); a.add_argument("--initialize",action="store_true"); a.add_argument("--train",choices=VARIANTS); a.add_argument("--evaluate",choices=VARIANTS); a.add_argument("--aggregate",action="store_true"); p.add_argument("--max-units",type=int)
    x=p.parse_args()
    if x.initialize: init_protocol()
    elif x.train: train(x.train,x.max_units)
    elif x.evaluate: evaluate(x.evaluate,x.max_units)
    else: aggregate()


if __name__ == "__main__": main()
