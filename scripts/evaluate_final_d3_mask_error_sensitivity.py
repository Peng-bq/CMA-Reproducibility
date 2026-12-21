"""Mask-error sensitivity for the frozen CenterMamba Binary+D3 CMA.

The observed tensor and true degradation are held fixed.  Only the validity
mask supplied to the frozen D3 adapter is perturbed.  This script seals a new
protocol before evaluating and writes row-level and fold-level summaries.
"""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse, csv, hashlib, json, statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

import descriptor_binary_final as d3
import evaluate_jprs_fixed_mask_metrics as fixed
import evaluate_realistic_degradation_protocol as realistic

PROJECT_ROOT = workspace_root()
OUT = resolve_asset_path(PROJECT_ROOT / "final_evidence/cross_backbone_final_d3/centermamba_mask_error")
MANIFEST = OUT / "mask_error_protocol_manifest.json"
PROTOCOL_ID = "cma_mask_error_sensitivity_final_d3_v1"
RATES = (0.05, 0.10, 0.20)
MODES = ("false_positive", "false_negative", "mixed")
REALIZATIONS = (0,)
BOOTSTRAP_SEED = 20260923
BOOTSTRAP_RESAMPLES = 10000

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()

def canonical(x: Any) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()

def read(path: Path): return json.loads(path.read_text(encoding="utf-8"))
def write(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

def seal():
    if MANIFEST.exists():
        print(json.dumps({"status":"ALREADY_SEALED", "sha256":sha(MANIFEST)})); return
    protocol = {
        "status":"SEALED_BEFORE_FINAL_D3_MASK_ERROR_TEST",
        "protocol_id":PROTOCOL_ID,
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "method":"CenterMamba Binary hard gate + D3 descriptor; bottleneck=16",
        "gate":"I[q>0]", "descriptor":"[q,s-/B,r-/B]",
        "scope":"27 frozen CenterMamba units; only supplied validity mask is perturbed",
        "error_modes":{
            "false_positive":"flip true-valid bands to unavailable",
            "false_negative":"flip true-missing bands to available",
            "mixed":"apply both flips within their eligible pools"},
        "error_rates":list(RATES), "realizations":list(REALIZATIONS),
        "seed_rule":"uint32_le(SHA256(protocol_id|condition|mode|rate|realization|sample_id)[0:8])",
        "observed_tensor_policy":"unchanged; B0 and CMA receive identical observed tensor",
        "inference_unit":"spatial fold after averaging three initialization seeds",
        "dependencies":{
            "descriptor_runner":sha(resolve_asset_path(PROJECT_ROOT/"scripts/descriptor_binary_final.py")),
            "fixed_evaluator":sha(resolve_asset_path(PROJECT_ROOT/"scripts/evaluate_jprs_fixed_mask_metrics.py")),
            "realistic_protocol":sha(resolve_asset_path(PROJECT_ROOT/"final_evidence/realistic_degradation/realistic_degradation_protocol_manifest.json"))},
    }
    protocol["semantic_sha256"] = canonical(protocol)
    write(MANIFEST, protocol)
    (OUT/"mask_error_protocol_manifest.md").write_text(
        "# Final D3 mask-error sensitivity protocol\n\n"
        f"Protocol: `{PROTOCOL_ID}`\n\nSemantic SHA-256: `{protocol['semantic_sha256']}`\n\n"
        "Only the supplied validity mask is perturbed; observed tensors, true masks, "
        "B0 checkpoints, D3 checkpoints, splits, and preprocessing are frozen.\n",
        encoding="utf-8")
    print(json.dumps({"status":"SEALED", "semantic_sha256":protocol["semantic_sha256"], "file_sha256":sha(MANIFEST)}))

class MaskErrorDataset(Dataset):
    def __init__(self, base, condition, mode, rate, realization):
        self.base, self.condition, self.mode = base, condition, mode
        self.rate, self.realization = float(rate), int(realization)
    def __len__(self): return len(self.base)
    def __getitem__(self, index):
        item = dict(self.base[index]); true = item["band_valid_mask"].clone().bool()
        valid = torch.nonzero(true, as_tuple=False).flatten().cpu().numpy()
        missing = torch.nonzero(~true, as_tuple=False).flatten().cpu().numpy()
        key = f"{PROTOCOL_ID}|{self.condition}|{self.mode}|{self.rate:.4f}|{self.realization}|{item['sample_id']}".encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
        supplied = true.clone()
        if self.mode in ("false_positive", "mixed") and len(valid):
            n = min(len(valid), max(1, int(round(len(valid)*self.rate))))
            supplied[torch.as_tensor(rng.choice(valid, n, replace=False), dtype=torch.long)] = False
        if self.mode in ("false_negative", "mixed") and len(missing):
            n = min(len(missing), max(1, int(round(len(missing)*self.rate))))
            supplied[torch.as_tensor(rng.choice(missing, n, replace=False), dtype=torch.long)] = True
        item["band_valid_mask"] = supplied
        item["sample_id"] = f"{item['sample_id']}:mask-error:{self.mode}:{self.rate}:{self.realization}"
        item["corruption_representation"] = "observed_tensor_fixed_mask_only_perturbed"
        return item

def conditions(source, masks):
    zero, _, _ = fixed.final.center_primary.make_test_datasets(source)
    out = {n:zero[n] for n in ("clean","random_drop_30","contiguous_drop_20","random_drop_10","random_drop_50","contiguous_drop_10","contiguous_drop_30")}
    for item in realistic.condition_records_for_source(source, masks):
        name = str(item["degradation_condition"])
        out[name] = realistic.FixedWavelengthMaskDataset(zero["clean"], item["masked_band_indices_0_based"], name)
    return out

def unit_path(source):
    k=source["key"]; return OUT/"units"/str(k["scene"])/str(k["fold"])/f"model_seed_{k['initialization']}.json"

def eval_unit(source, masks, device):
    ds = conditions(source, masks); clean=ds["clean"]; seed=int(source["key"]["initialization"])
    d3.ensure_source(source); d3.seed_everything(seed)
    model=d3.model_for("d3", source, clean, device); classes=int(source["data"]["num_classes"])
    records=[]; audits=[]
    for condition, base in ds.items():
        b0,cma,audit=fixed._eval_pair(model, base, device, classes, clean=(condition=="clean"))
        if audit is not None: audits.append({"condition":condition, **audit})
        def add(mode, rate, realization, b, c):
            meta={"scene":source["key"]["scene"],"fold":int(str(source["key"]["fold"]).rsplit("_",1)[1]),"model_seed":seed,"condition":condition,"error_mode":mode,"error_rate":rate,"realization":realization}
            records.extend([{**meta,"model":name,"metrics":m} for name,m in (("b0",b),("cma",c))])
        add("none",0.0,0,b0,cma)
        for mode in MODES:
            for rate in RATES:
                for realization in REALIZATIONS:
                    pert=MaskErrorDataset(base,condition,mode,rate,realization)
                    b,c,_=fixed._eval_pair(model,pert,device,classes,clean=False); add(mode,rate,realization,b,c)
    del model; torch.cuda.empty_cache()
    return {"status":"COMPLETE","unit":{"scene":source["key"]["scene"],"fold":source["key"]["fold"],"model_seed":seed},"records":records,"clean_audits":audits}

def evaluate(max_units=None):
    payload=read(MANIFEST); assert payload["status"]=="SEALED_BEFORE_FINAL_D3_MASK_ERROR_TEST"
    _, masks=realistic.validate_protocol(resolve_asset_path(PROJECT_ROOT/"final_evidence/realistic_degradation/realistic_degradation_protocol_manifest.json"))
    # Each of the 27 units contains many paired inference passes.  Keeping
    # loaders in the main process prevents the managed server's conservative
    # file-descriptor limit from terminating a long sealed evaluation.
    fixed.NUM_WORKERS = 0
    device=torch.device("cuda"); done=0
    for source in d3.sources():
        d3.ensure_source(source); p=unit_path(source)
        if p.exists(): continue
        if max_units is not None and done>=max_units: break
        print(json.dumps({"event":"unit_start","unit":d3.unit_id(source)}),flush=True)
        write(p,eval_unit(source,masks,device)); done+=1
        print(json.dumps({"event":"unit_complete","unit":d3.unit_id(source)}),flush=True)
    print(json.dumps({"status":"EVALUATION_YIELD","completed_now":done}))

def bootstrap(vals, seed):
    a=np.asarray(vals,float); rng=np.random.default_rng(seed); means=a[rng.integers(0,len(a),(BOOTSTRAP_RESAMPLES,len(a)))].mean(1)
    return float(a.mean()),float(np.quantile(means,.025)),float(np.quantile(means,.975)),int((a>0).sum())

def aggregate():
    units=[read(p) for p in sorted((OUT/"units").glob("*/*/model_seed_*.json"))]
    if len(units)!=27: raise RuntimeError(f"expected 27 units, found {len(units)}")
    rows=[]
    for u in units:
        rec={}
        for r in u["records"]:
            key=tuple(r[k] for k in ("scene","fold","model_seed","condition","error_mode","error_rate","realization")); rec.setdefault(key,{})[r["model"]]=r["metrics"]
        for key,pair in rec.items():
            if set(pair)!={"b0","cma"}: raise RuntimeError(f"unpaired {key}")
            row={k:v for k,v in zip(("scene","fold","model_seed","condition","error_mode","error_rate","realization"),key)}
            row.update({"b0_oa":pair["b0"]["oa"],"cma_oa":pair["cma"]["oa"],"delta_oa":pair["cma"]["oa"]-pair["b0"]["oa"]}); rows.append(row)
    def csvwrite(path, data):
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    summaries=[]
    keys=sorted({(r["condition"],r["error_mode"],r["error_rate"],r["realization"]) for r in rows},key=str)
    for condition,mode,rate,realization in keys:
        items=[r for r in rows if (r["condition"],r["error_mode"],r["error_rate"],r["realization"])==(condition,mode,rate,realization)]
        foldmeans=[statistics.mean(r["delta_oa"] for r in items if r["scene"]==scene and r["fold"]==fold) for scene in sorted({r["scene"] for r in items}) for fold in sorted({r["fold"] for r in items if r["scene"]==scene})]
        mean,lo,hi,pos=bootstrap(foldmeans,BOOTSTRAP_SEED+len(summaries)); summaries.append({"condition":condition,"error_mode":mode,"error_rate":rate,"realization":realization,"spatial_folds":9,"delta_oa_pp":100*mean,"ci95_low_pp":100*lo,"ci95_high_pp":100*hi,"positive_folds":f"{pos}/9"})
    csvwrite(OUT/"final_mask_error_condition_level.csv",rows); csvwrite(OUT/"final_mask_error_sensitivity.csv",summaries)
    print(json.dumps({"status":"COMPLETE","units":len(units),"summary":str(OUT/"final_mask_error_sensitivity.csv")}))

if __name__=="__main__":
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True); g.add_argument("--seal",action="store_true"); g.add_argument("--evaluate",action="store_true"); g.add_argument("--aggregate",action="store_true"); p.add_argument("--max-units",type=int)
    a=p.parse_args(); seal() if a.seal else evaluate(a.max_units) if a.evaluate else aggregate()
