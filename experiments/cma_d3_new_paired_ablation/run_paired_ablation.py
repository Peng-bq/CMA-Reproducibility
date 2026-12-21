"""Frozen four-arm development experiment. Real execution requires a separate permit."""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
import ast
from collections import defaultdict
from contextlib import contextmanager
import csv
from fractions import Fraction
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import stat
import sys
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader


ROOT = workspace_root()
EXPERIMENT = resolve_asset_path(ROOT / "experiments/cma_d3_new_paired_ablation")
P0 = resolve_asset_path(ROOT / "experiments/cma_p0_review")
PARITY = resolve_asset_path(ROOT / "experiments/cma_d3_frozen_parity")
READER = resolve_asset_path(ROOT / "experiments/cma_d3_data_recovery/development_patch_reader.py")
PROTOCOL = "Gate-D3-NewPaired-v1"
SCENES = ("honghu", "salinas")
ARMS = ("q-only", "D3")
FOLD, SEED, BUDGET, STEPS, BATCH = "rep_fold_1", 20260911, "total_steps", 4800, 16
TRAIN_VIEWS = ("clean", "random_drop_30", "contiguous_drop_20")
SEEN = TRAIN_VIEWS[1:]
UNSEEN = ("random_drop_10", "random_drop_50", "contiguous_drop_10", "contiguous_drop_30")
EDGES = ("short_edge", "long_edge", "both_edges")
IRREGULAR = "five_block_dropout"
ABSORPTION = {"honghu":"o2a_755_770_plus_h2o_930_970",
              "salinas":"retained_channels_adjacent_to_standard_aviris_absorption_gaps"}
SHAPES = {"honghu":(440, 220, 270, 22), "salinas":(320, 160, 204, 16)}
FREEZE = {
    "protocol_v1.md":"475ddbc6d7140bb278bdfc18c803f9221f25aa7a72cf4384584adf9d256e5aa9",
    "experiment_matrix.csv":"07e9553983f03ffe88def411fade34a33b65e05e92aea6da8cac2cff43358740",
    "evaluation_protocol.md":"2d3fc970a57b4b666faaedacb39a8e50e9c0f747e92321f40ac4cf0e9feeb473",
    "shared_feature_binding.md":"aeb9b887156e960c61d2a6ab70a9c8a5ac95888bf3efb3f807765a51ecdcc2c8",
    "initialization_parity.md":"cb2cc4a5a1ef9ebfae8ffdd7b71273fc35d45ed3e779dd067982c4c1660517c8",
    "resource_budget.md":"7d3d457d80a6030d25ee3f6e789d85385e18f1ced3205d4246772743bb371138",
}
READER_SHA = "6454c84e28aa136dbd269c9b60d2e6fb743acd1d9543eb6c3b2f0d6e55e5823b"
B4_SHA = "61243aa49cfae037d592efbc673867c6d05e15784a00c0d9b65926e123ce3736"
EVIDENCE_SHA = "af7f58b3f999a688d243176bf7ca188879b3139aab26e96a0333e48b2f677414"
GUARD_SHA = "6e0156bbbc8e39b52283fbb484a0b9c15740679b548256ed4783cd58e12ea37a"
METRICS_SHA = "7a89b9239a057f746dc3f7e69d5a87236b5a6e795c8338ee27d4c7ccec9b93ef"
P0_SHA = "74a00a72729d0b06d53a5dfe832f2681b379f27ee48375263656887e462bd1f5"
PARITY_STATUS_SHA = "80fd73a9ebe6ba7af21a6dc870fab842ab11d07e19dc8724e2b94dbd57b74cdf"
INITIAL_SHA = "ecc424f4826120b3512f8cf4a91c4e4423c69396f05a6421e1cb452248fce5a2"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def array_sha(x):
    return sha(np.ascontiguousarray(x).tobytes())


def tensor_sha(x):
    return array_sha(x.detach().cpu().numpy())


def state_sha(module):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def checked(path, expected):
    path = resolve_asset_path(path)
    require(path.is_relative_to(ROOT) and not path.is_relative_to(resolve_asset_path(ROOT/"data"))
            and path.resolve(strict=True) == path and path.is_file(), f"Untrusted file path: {path}")
    data = path.read_bytes()
    require(sha(data) == expected, f"SHA256 changed: {path}")
    return data


def import_locked(path, expected, name):
    data = checked(path, expected)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(data, str(path), "exec"), vars(module))
    return module


def b4_type():
    sys.path.insert(0, str(resolve_asset_path(ROOT/"src")))
    return import_locked(resolve_asset_path(P0/"p0_models.py"), B4_SHA, "paired_frozen_b4").MechanismAdapter


def metrics_function():
    path = resolve_asset_path(ROOT/"src/lambda_mamba/engine/metrics.py")
    return import_locked(path, METRICS_SHA, "paired_frozen_metrics").classification_metrics


def conditions(scene):
    return ("clean", *SEEN, *UNSEEN, ABSORPTION[scene], *EDGES, IRREGULAR)


def frozen_identity():
    return [(scene, FOLD, SEED, arm, BUDGET, STEPS) for scene in SCENES for arm in ARMS]


def validate_matrix(rows):
    got = [(r["scene_key"], r["fold"], int(r["seed"]), r["arm"], r["budget"],
            int(r["optimization_updates"])) for r in rows]
    require(got == frozen_identity(), "The only supported matrix is the exact frozen four rows")
    for r in rows:
        n, n_val, _, _ = SHAPES[r["scene_key"]]
        require(r["batch_size"] == "16" and r["optimizer"] == "AdamW"
                and r["learning_rate"] == "0.001" and r["weight_decay"] == "0.0001"
                and r["train_centers"] == str(n) and r["val_centers"] == str(n_val)
                and r["adapter_nominal_parameters"] == "2176"
                and r["expected_initial_adapter_tensor_sha256"] == INITIAL_SHA
                and r["reader_sha256"] == READER_SHA
                and r["current_fit_ready"] == r["execution_authorized"] == "false",
                "Invalid frozen row settings")
    for a,b in zip(rows[::2],rows[1::2]):
        for key in a.keys() - {"arm","descriptor","adapter_functionally_available_parameters",
                               "future_arm_output_dir","train_arm_descriptor_sha256"}:
            require(a[key] == b[key], f"Both arms must share {key}")
    return {scene:{arm:rows[2*i+j] for j,arm in enumerate(ARMS)} for i,scene in enumerate(SCENES)}


def load_freeze():
    data = {name:checked(EXPERIMENT/name,value) for name,value in FREEZE.items()}
    return validate_matrix(list(csv.DictReader(io.StringIO(data["experiment_matrix.csv"].decode("utf-8-sig")))))


def authorization(path, directory=EXPERIMENT):
    require(path is not None, "--execute requires an independently issued authorization file")
    path = resolve_asset_path(path).absolute()
    parent = directory/"authorizations"
    require(path.parent == parent and path.name.endswith(".json") and path.resolve(strict=True) == path
            and stat.S_ISREG(path.stat().st_mode) and path.stat().st_size <= 8192,
            "Authorization must be a regular file under the experiment authorizations directory")
    doc = json.loads(path.read_text(encoding="utf-8"))
    run_id = doc.get("run_id")
    require(type(run_id) is str and re.fullmatch(r"[a-z0-9][a-z0-9_-]{7,63}",run_id) is not None
            and path.name == f"{run_id}.json", "Invalid approved run_id")
    must_equal = {"decision":"AUTHORIZE_EXECUTION", "protocol_id":PROTOCOL,
                  "protocol_sha256":FREEZE["protocol_v1.md"], "matrix_sha256":FREEZE["experiment_matrix.csv"],
                  "evaluation_sha256":FREEZE["evaluation_protocol.md"], "runner_sha256":sha(Path(__file__).read_bytes()),
                  "scenes":list(SCENES), "arms":list(ARMS), "fold":FOLD, "seed":SEED, "budget":BUDGET,
                  "steps_per_arm":STEPS, "run_id":run_id}
    require(doc == must_equal, "Authorization does not bind this runner and the complete frozen design")
    return doc


def tensor_zip(blob):
    with ZipFile(io.BytesIO(blob)) as record:
        names = record.namelist()
        require(len(set(names)) == len(names) and sum(n.endswith("/data.pkl") for n in names) == 1
                and all(re.fullmatch(r"[^/]+/(?:data\.pkl|version|byteorder|data/[0-9]+|\.data/serialization_id)",n)
                        for n in names)
                and sum(i.file_size for i in record.infolist()) < 2_000_000,
                "Unsupported or oversized Torch tensor archive")
    return torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)


def arm_descriptor(d, arm):
    if arm == "D3":
        return d
    require(arm == "q-only", "Unknown descriptor arm")
    result = d.clone()
    result[:,1:] = 0
    return result


def metadata_rows(reader, role, condition):
    rows = [reader.view_metadata(role,j,SEED,condition) for j in range(reader.count(role))]
    return [r["sample_id"] for r in rows], np.stack([r["band_valid_mask"] for r in rows])


def tensor_fields(data, n, classes):
    shapes = {"z":(n,64),"d":(n,3),"base":(n,classes),"y":(n,)}
    require(set(data) == set(shapes), "Expected z/d/base/y")
    for k,t in data.items():
        require(type(t) is torch.Tensor and tuple(t.shape) == shapes[k] and t.is_contiguous()
                and t.device.type == "cpu" and not t.requires_grad and torch.isfinite(t).all().item()
                and t.dtype == (torch.int64 if k=="y" else torch.float32), f"Invalid tensor: {k}")
    require(bool(((data["y"] >= 0)&(data["y"] < classes)).all()), "Labels outside frozen classes")
    return {k:tensor_sha(t) for k,t in data.items()}


def descriptor_oracle(mask):
    missing = ~mask
    starts = missing.copy()
    starts[:,1:] &= ~missing[:,:-1]
    run = missing[:,0].astype(np.int64)
    longest = run.copy()
    for band in range(1, mask.shape[1]):
        run = np.where(missing[:,band], run+1, 0)
        np.maximum(longest, run, out=longest)
    return np.stack((missing.sum(axis=1),starts.sum(axis=1),longest),axis=1).astype(np.float32)/np.float32(mask.shape[1])


def check_descriptor(d, mask):
    oracle = descriptor_oracle(mask)
    value = d.numpy()
    require(np.all(np.abs(value-oracle) <= np.abs(np.spacing(oracle))) and np.all(value[oracle==0]==0)
            and np.array_equal(value[:,0] > 0, (~mask).any(axis=1)), "Descriptor slots disagree with original masks")


def train_cache(scene, rows, reader):
    a, b = (rows[arm] for arm in ARMS)
    n, _, _, classes = SHAPES[scene]
    cache_path = resolve_asset_path(P0/"neurocomputing_exploration_v1/caches")/f"{scene}_train_features.pt"
    require(str(cache_path) == a["train_cache_path"], "Unexpected Train cache path")
    payload = tensor_zip(checked(cache_path, a["train_cache_sha256"]))
    require(set(payload)=={"features","train_centers","view_sample_ids","view_mask_sha256",
                           "source_checkpoint","split_sha256"}, "Unexpected Train archive structure")
    require(payload["source_checkpoint"] == {"path":a["frozen_checkpoint_path"], "sha256":a["frozen_checkpoint_sha256"]}
            and payload["split_sha256"] == a["split_semantic_sha256"]
            and reader.count("train") == payload["train_centers"] == n, "Train cache provenance mismatch")
    data = payload["features"]
    hashes = tensor_fields(data, 3*n, classes)
    require(hashes == json.loads(a["train_cache_field_sha256_json"]), "Train tensor fingerprints changed")
    by_view = [metadata_rows(reader,"train",view) for view in TRAIN_VIEWS]
    ids, masks = zip(*by_view)
    mask_hashes = [array_sha(m) for m in masks]
    require(list(ids) == payload["view_sample_ids"]
            and [sha("\n".join(v).encode()) for v in ids] == json.loads(a["train_view_ids_sha256_json"])
            and mask_hashes == payload["view_mask_sha256"] == json.loads(a["train_view_mask_sha256_json"]),
            "Train views or masks do not match")
    require(np.array_equal(data["y"].numpy(),np.tile(np.repeat(np.arange(classes,dtype=np.int64),20),3)),
            "Train class order mismatch")
    check_descriptor(data["d"],np.concatenate(masks))
    d_q = arm_descriptor(data["d"],"q-only")
    require(tensor_sha(d_q) == a["train_arm_descriptor_sha256"]
            and tensor_sha(data["d"]) == b["train_arm_descriptor_sha256"] == hashes["d"]
            and d_q.data_ptr()!=data["d"].data_ptr() and tensor_sha(d_q[:,0])==tensor_sha(data["d"][:,0])
            and torch.count_nonzero(d_q[:,1:]).item()==0, "Descriptor-only intervention failed")
    return data


def batch_schedule(n):
    schedule = []
    while len(schedule) < STEPS:
        loader = DataLoader(range(40*n), batch_size=BATCH, shuffle=True, num_workers=0,
                            generator=torch.Generator().manual_seed(SEED))
        for batch in loader:
            block = batch // n
            view = torch.where(block<34,0,torch.where(block<37,1,2))
            schedule.append(view*n + batch%n)
            if len(schedule) == STEPS:
                break
    return tuple(schedule)


def schedule_evidence(schedule, d, n):
    digest = hashlib.sha256()
    size = missing = all_clean = 0
    views = np.zeros(3,dtype=np.int64)
    for idx in schedule:
        selected = idx.numpy()
        digest.update(selected.tobytes())
        count = int((d[idx,0]>0).sum())
        size += idx.numel()
        missing += count
        all_clean += int(count == 0)
        views += np.bincount(selected//n,minlength=3)
    return {"steps":len(schedule),"batch_schedule_sha256":digest.hexdigest(),"total_exposures":size,
            "missing_exposures":missing,"all_clean_batches":all_clean,"view_exposures":views.tolist()}


def expected_schedule(row):
    return {"steps":STEPS,"batch_schedule_sha256":row["batch_schedule_sha256"],"total_exposures":76800,
            "missing_exposures":int(row["missing_exposures_per_arm"]),"all_clean_batches":int(row["all_clean_batches_per_arm"]),
            "view_exposures":json.loads(row["training_view_exposures_json"])}


def load_val_metadata(scene, row, reader, locked):
    _, n, _, classes = SHAPES[scene]
    rows = json.loads(row["ordered_val_group_lock_json"])
    require(set(rows) == set(conditions(scene)), "Val conditions differ from frozen design")
    output = {}
    for condition in conditions(scene):
        ids, mask = metadata_rows(reader,"val",condition)
        nested = locked["conditions"][condition]
        f0 = nested["F0"]
        reference = resolve_asset_path(P0/"neurocomputing_exploration_v1/evaluation")/scene/"logits/total_steps/F0"/f"{condition}.npz"
        require(str(reference)==f0["path"],"Unregistered Val label archive")
        # Only y, ids and Mask are read from this development archive. Its logits
        # do not define the new F0 or any data comparison in this experiment.
        with np.load(io.BytesIO(checked(reference,f0["sha256"])),allow_pickle=False) as old:
            y = old["y"]
            require(old["sample_ids"].tolist()==ids and str(old["mask_sha256"])==array_sha(mask),
                    "Archive labels are not bound to these ordered Val conditions")
        got = {"rows":len(ids),"ordered_id_sha256":sha("\n".join(ids).encode()),"mask_sha256":array_sha(mask)}
        require(got==rows[condition] and len(ids)==n==len(set(ids)) and y.dtype==np.int64
                and np.array_equal(y,np.repeat(np.arange(classes,dtype=np.int64),10)), "Invalid fixed Val record")
        require(mask.all() if condition=="clean" else (~mask.all(axis=1)).all(), "Clean/missing mask disagreement")
        output[condition] = {"ids":np.asarray(ids),"mask":mask,"y":y,"label_archive_sha256":f0["sha256"]}
    return output


def initial_state():
    torch.manual_seed(SEED)
    first = nn.Sequential(nn.Linear(67,16),nn.GELU(),nn.Linear(16,64))
    nn.init.zeros_(first[-1].weight)
    nn.init.zeros_(first[-1].bias)
    require(state_sha(first)==INITIAL_SHA,"Initialization differed from frozen fingerprint")
    return first.state_dict()


def make_pair(backbone, adapter_type, init):
    models = {arm:adapter_type(backbone,"B4") for arm in ARMS}
    for model in models.values():
        model.adapter.load_state_dict(init, strict=True)
        require(model.trainable_count()==2176 and state_sha(model.adapter)==INITIAL_SHA,
                "Both arms must use the frozen full initialization")
    left,right = (models[arm] for arm in ARMS)
    require(left.backbone is right.backbone and all(a.data_ptr()!=b.data_ptr()
            for a,b in zip(left.adapter.parameters(),right.adapter.parameters())), "Model sharing contract changed")
    optimizers = {arm:torch.optim.AdamW(m.adapter.parameters(),lr=0.001,weight_decay=0.0001)
                  for arm,m in models.items()}
    x,y = (optimizers[arm] for arm in ARMS)
    require(x is not y and not x.state and not y.state and x.defaults==y.defaults, "Optimizers must be separate and fresh")
    return models,optimizers


def write_json(path, value):
    with path.open("x",encoding="utf-8") as out:
        json.dump(value,out,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)
        out.write("\n")


def fit(model, optimizer, data, arm, schedule, train_centers, trace):
    d = arm_descriptor(data["d"],arm)
    original = {k:tensor_sha(v) for k,v in data.items()}
    frozen = state_sha(model.backbone)
    require(state_sha(model.adapter)==INITIAL_SHA and not optimizer.state, "Fit started without locked independent state")
    model.train()
    digest = hashlib.sha256()
    all_clean = missing = count = updates = 0
    views = np.zeros(3,dtype=np.int64)
    for step,idx in enumerate(schedule,1):
        z,desc,base,y = data["z"][idx],d[idx],data["base"][idx],data["y"][idx]
        optimizer.zero_grad(set_to_none=True)
        logits = model.from_features(z,desc,base)
        loss = F.cross_entropy(logits,y,reduction="none").mean()
        require(torch.isfinite(loss).item(),"Nonfinite mixed CE")
        n_missing = int((desc[:,0] > 0).sum())
        if n_missing:
            require(loss.requires_grad,"B4 missing branch lost the gradient")
            loss.backward()
        else:
            require(not loss.requires_grad,"Clean branch was not an exact bypass")
            for param in model.adapter.parameters():
                param.grad = torch.zeros_like(param)
            all_clean += 1
        optimizer.step()
        updates += 1
        count += idx.numel()
        missing += n_missing
        selected = idx.numpy()
        views += np.bincount(selected//train_centers,minlength=3)
        digest.update(selected.tobytes())
        trace.write(json.dumps({"step":step,"loss":float(loss.detach()),"missing_in_batch":n_missing,
                               "missing_exposures":missing,"total_exposures":count})+"\n")
    require(state_sha(model.backbone)==frozen and not any(m.training for m in model.backbone.modules())
            and all(not p.requires_grad for p in model.backbone.parameters()) and
            all(torch.isfinite(p).all().item() for p in model.adapter.parameters()),"Invalid or changed Frozen/model state")
    require(original=={k:tensor_sha(v) for k,v in data.items()},"Training modified shared input tensors")
    return {"steps":updates,"total_exposures":count,"missing_exposures":missing,
            "all_clean_batches":all_clean,"view_exposures":views.tolist(),
            "batch_schedule_sha256":digest.hexdigest()}


def prepare_common_condition(backbone, adapter_type, clean, meta, wave, batch, device):
    n = len(clean)
    outputs = {"z":[],"d":[],"base":[]}
    steps = []
    input_sha = hashlib.sha256()
    with torch.inference_mode():
        weights = torch.from_numpy(wave.copy()).to(device)
        for start in range(0,n,batch):
            stop = min(start+batch,n)
            mask = meta["mask"][start:stop]
            x = clean[start:stop].copy()
            x[~mask] = 0.0
            input_sha.update(x.tobytes())
            z = backbone.forward_features(torch.from_numpy(x).to(device))
            base = backbone.classify_features(z)
            d = adapter_type.descriptor(torch.from_numpy(mask).to(device),weights).to(z.dtype)
            for name,t in (("z",z),("d",d),("base",base)):
                require(t.dtype==torch.float32 and torch.isfinite(t).all().item(),"Invalid new Frozen features")
                outputs[name].append(t.cpu().numpy().copy())
            steps.append((start,stop))
    arrays = {name:np.concatenate(v) for name,v in outputs.items()}
    arrays.update(y=meta["y"], mask=meta["mask"], sample_ids=meta["ids"], batch_boundaries=np.asarray(steps,dtype=np.int64))
    check_descriptor(torch.from_numpy(arrays["d"]),arrays["mask"])
    return arrays,input_sha.hexdigest()


def persist_common(path, arrays, condition, frozen_sha, provenance):
    fingerprint = {k:array_sha(a) for k,a in arrays.items()}
    identity = {"condition":condition,"frozen_checkpoint_sha256":frozen_sha,
                "mask_sha256":fingerprint["mask"],"array_sha256":fingerprint,"provenance":provenance}
    with path.open("xb") as stream:
        np.savez_compressed(stream,**arrays,identity_json=json.dumps(identity,sort_keys=True))
    path.chmod(0o444)
    return identity | {"file_sha256":sha(path.read_bytes())}


def open_common(path, record):
    blob=path.read_bytes()
    require(sha(blob)==record["file_sha256"],"Shared Val file changed")
    with np.load(io.BytesIO(blob),allow_pickle=False) as cache:
        identity = json.loads(str(cache["identity_json"]))
        require(identity=={k:v for k,v in record.items() if k!="file_sha256"},"Shared Val identity changed")
        arrays={k:cache[k] for k in identity["array_sha256"]}
    require({k:array_sha(a) for k,a in arrays.items()}==identity["array_sha256"],"Shared Val tensor changed")
    for value in arrays.values():
        value.flags.writeable=False
    return arrays


def eval_shared(models, arrays, device):
    # One device copy of each prepared array, then both arms consume the same z/base.
    common = {k:torch.from_numpy(arrays[k].copy()).to(device) for k in ("z","d","base")}
    prediction = {"F0":arrays["base"]}
    with torch.inference_mode():
        for arm in ARMS:
            model = models[arm].eval()
            d = arm_descriptor(common["d"],arm)
            result = [model.from_features(common["z"][a:b],d[a:b],common["base"][a:b]).cpu().numpy().copy()
                      for a,b in arrays["batch_boundaries"]]
            prediction[arm]=np.concatenate(result)
    require(all(p.dtype==np.float32 and p.shape==arrays["base"].shape and np.isfinite(p).all()
                for p in prediction.values()),"Invalid paired evaluation logits")
    for k,value in common.items():
        require(tensor_sha(value)==array_sha(arrays[k]),"Val inputs changed during evaluation")
    return prediction


def condition_metrics(scene, condition, y, logits, classes, scoring):
    pred = {s:v.argmax(axis=1) for s,v in logits.items()}
    actual = {s:scoring(y,p,classes) for s,p in pred.items()}
    row = {"scene":scene,"fold":FOLD,"seed":SEED,"condition":condition,"samples":len(y)}
    for arm, scores in actual.items():
        row[f"{arm}_correct"] = int((pred[arm]==y).sum())
        for key in ("oa","aa","kappa"):
            row[f"{arm}_{key}"] = scores[key]*(100 if key!="kappa" else 1)
    f0_correct = pred["F0"] == y
    row["delta_struct_pp"] = (row["D3_correct"]-row["q-only_correct"])*100/len(y)
    for arm in ARMS:
        correct = pred[arm]==y
        harm = int((f0_correct & ~correct).sum())
        rescue = int((~f0_correct & correct).sum())
        flips = pred[arm]!=pred["F0"]
        drift = np.abs(logits[arm].astype(np.float64)-logits["F0"].astype(np.float64))
        recovery = (row[f"{arm}_correct"]-row["F0_correct"])*100/len(y)
        require(row[f"{arm}_correct"]-row["F0_correct"] == rescue-harm, "Net recovery identity failed")
        row.update({f"{arm}_recovery_pp":recovery,f"{arm}_harm":harm,f"{arm}_rescue":rescue,
                    f"{arm}_harm_over_n":harm/len(y),f"{arm}_harm_over_f0_correct":harm/row["F0_correct"] if row["F0_correct"] else None,
                    f"{arm}_flip_count":int(flips.sum()),f"{arm}_flip_rate":float(flips.mean()),
                    f"{arm}_wrong_to_wrong_flip":int((~f0_correct & ~correct & flips).sum()),
                    f"{arm}_logit_difference_max":float(drift.max()),f"{arm}_logit_difference_mean":float(drift.mean()),
                    f"{arm}_bitwise_equal_to_F0":logits[arm].tobytes()==logits["F0"].tobytes()})
    return row


def evaluation_summary(rows):
    by = {(r["scene"],r["condition"]):r for r in rows}
    groups = []
    issues = []
    completion = {"scope":"EXPLORATORY_DEVELOPMENT","expected_condition_records":24,"observed_records":len(rows)}
    if len(rows)!=24 or set(by)!={(s,c) for s in SCENES for c in conditions(s)}:
        return groups, completion | {"decision":"INCOMPLETE_PAIRED_COVERAGE"}
    value_columns = [f"{arm}_{key}" for arm in ("F0",*ARMS) for key in ("oa","aa","kappa")]
    value_columns += ["delta_struct_pp",*(f"{arm}_recovery_pp" for arm in ARMS)]
    primary_by_scene = {}
    unseen_by_scene = {}
    harm_by_scene = {}

    def scene_average_delta(scene, buckets):
        values = []
        for bag in buckets:
            paired = [by[scene,c] for c in bag]
            values.append(sum(Fraction(100*(r["D3_correct"]-r["q-only_correct"]),r["samples"])
                              for r in paired)/len(paired))
        return sum(values)/len(values)

    for scene in SCENES:
        families = ((ABSORPTION[scene],),EDGES,(IRREGULAR,))
        held = tuple(c for family in families for c in family)
        entries = {"Clean":(("clean",),),"Seen":(SEEN,),"Unseen severity":(UNSEEN,),
                   "Held-out five conditions":(held,),"Held-out three families":families}
        for name,buckets in entries.items():
            def average(key):
                return float(np.mean([np.mean([by[scene,k][key] for k in bag]) for bag in buckets]))
            groups.append({"scene":scene,"group":name,**{key:average(key) for key in value_columns}})
            groups[-1]["delta_struct_pp"] = float(scene_average_delta(scene,buckets))
        primary_by_scene[scene] = scene_average_delta(scene,families)
        unseen_by_scene[scene] = scene_average_delta(scene,(UNSEEN,))
        clean = by[scene,"clean"]
        if not all(clean[f"{a}_bitwise_equal_to_F0"] and clean[f"{a}_flip_count"]==0 for a in ARMS):
            issues.append(f"Clean preservation failed: {scene}")
        denominators = [sum(by[scene,c]["F0_correct"] for c in family) for family in families]
        harm_by_scene[scene] = (sum(Fraction(100*sum(by[scene,c]["D3_harm"]-by[scene,c]["q-only_harm"]
                         for c in family),n) for family,n in zip(families,denominators))/len(families)
                         if all(denominators) else None)
    base_groups=groups.copy()
    for name in dict.fromkeys(r["group"] for r in base_groups):
        selected=[r for r in base_groups if r["group"]==name]
        groups.append({"scene":"equal_scene_mean","group":name,
                       **{key:float(np.mean([r[key] for r in selected])) for key in value_columns}})
    primary = sum(primary_by_scene.values())/len(SCENES)
    unseen = sum(unseen_by_scene.values())/len(SCENES)
    harm = sum(harm_by_scene.values())/len(SCENES) if all(v is not None for v in harm_by_scene.values()) else None
    ok = not issues and primary>=1 and all(v>0 for v in primary_by_scene.values()) and unseen>-1 and harm is not None and harm<1
    negative_counts = {arm:{scene:{"negative":sum(r["scene"]==scene and r["condition"]!="clean"
                        and r[f"{arm}_recovery_pp"]<0 for r in rows),"conditions":11} for scene in SCENES} for arm in ARMS}
    return groups, completion | {"primary_delta_pp":float(primary),
          "scene_delta_pp":{s:float(v) for s,v in primary_by_scene.items()},"unseen_delta_pp":float(unseen),
          "heldout_harm_guard_delta_pp":float(harm) if harm is not None else None,
          "heldout_harm_guard_by_scene":{s:float(v) if v is not None else None for s,v in harm_by_scene.items()},
          "negative_transfer_counts":negative_counts,"clean_issues":issues,
          "negative_structure_conditions":[[r["scene"],r["condition"],r["delta_struct_pp"]] for r in rows if r["delta_struct_pp"]<0],
          "negative_transfer_conditions":{arm:[[r["scene"],r["condition"],r[f"{arm}_recovery_pp"]]
                                          for r in rows if r[f"{arm}_recovery_pp"]<0] for arm in ARMS},
          "decision":"CLEAN_BINDING_FAIL" if issues else "PRACTICAL_JOINT_INCREMENT" if ok else "INCREMENT_NOT_ESTABLISHED"}


def write_csv(path, rows):
    if rows:
        with path.open("x",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def historical_identity():
    core = resolve_asset_path(P0/"formal_p0_v2_review_20261126/protocol_v2_core.json")
    old = json.loads(checked(PARITY/"runtime_environment.json",PARITY_STATUS_SHA))
    require(all(old["per_unit"][s]["status"]=="FROZEN_PARITY_FAIL" for s in SCENES),
            "Historical verdict differs")
    require(json.loads(checked(core,P0_SHA))["execution_status"]=="BLOCKED","P0 v2 drifted")
    locks = json.loads(checked(PARITY/"execution/frozen_parity_inputs.json",EVIDENCE_SHA))
    for rec in locks["source_locks"].values():
        checked(rec["path"],rec["sha256"])
    checked(resolve_asset_path(P0/"p0_models.py"),B4_SHA)
    checked(PARITY/"execution/run_frozen_parity.py",GUARD_SHA)
    checked(resolve_asset_path(ROOT/"src/lambda_mamba/engine/metrics.py"),METRICS_SHA)
    return locks


def preflight():
    matrix = load_freeze()
    locks = historical_identity()
    reader_type = import_locked(READER,READER_SHA,"paired_scoped_development_reader")
    require(str(torch.__version__)=="2.1.2+cu118" and np.__version__=="1.26.4"
            and torch.get_default_dtype()==torch.float32,"Frozen runtime versions/dtype differ")
    init = initial_state()
    loaded = {}
    reports = {}
    with patch.object(reader_type._Bsq,"_open",side_effect=ValueError("Raster payload opens forbidden in preflight")):
        for scene in SCENES:
            pair = matrix[scene]
            row = pair["D3"]
            reader = reader_type.DevelopmentPatchReader.for_scene(ROOT,scene)
            frozen = locks["units"][scene]["frozen"]
            require(frozen["path"]==row["frozen_checkpoint_path"] and frozen["sha256"]==row["frozen_checkpoint_sha256"]
                    and row["split_semantic_sha256"]==locks["units"][scene]["split_sha256"],
                    "Frozen or split identity differs")
            require(len(checked(frozen["path"],frozen["sha256"]))==frozen["bytes"],"Checkpoint size differs")
            data = train_cache(scene,pair,reader)
            order = batch_schedule(SHAPES[scene][0])
            schedule = schedule_evidence(order,data["d"],SHAPES[scene][0])
            require(schedule==expected_schedule(row),f"Training budget/batch order changed for {scene}")
            meta = load_val_metadata(scene,row,reader,locks["units"][scene])
            loaded[scene] = {"reader":reader,"train":data,"order":order,"meta":meta,"pair":pair}
            reports[scene] = {"frozen_checkpoint_sha256":frozen["sha256"],"train_file_sha256":row["train_cache_sha256"],
                              "train_field_sha256":{k:tensor_sha(v) for k,v in data.items()},
                              "q_only_descriptor_sha256":pair["q-only"]["train_arm_descriptor_sha256"],
                              "D3_descriptor_sha256":row["train_arm_descriptor_sha256"],
                              "plan_replay":schedule,"val_conditions_metadata_verified":list(meta),
                              "approved_development_centers":SHAPES[scene][:2]}
    report = {"status":"PASS","frozen_hashes":FREEZE,"matrix_rows":frozen_identity(),"planned_updates":4*STEPS,
              "shared_init_tensor_sha256":INITIAL_SHA,"protected_p0_v2_status":"BLOCKED",
              "old_frozen_parity_status":{s:"FROZEN_PARITY_FAIL" for s in SCENES},
              "model_checkpoint_deserializations":0,"raster_payload_reads":0,"frozen_forwards":0,
              "optimizer_updates":0,"approved_train_caches_loaded":len(loaded),
              "torch":str(torch.__version__),"numpy":np.__version__,"python":sys.version.split()[0],"units":reports}
    return loaded,init,locks,reader_type,report


def scoped_guard(locks, raster):
    # Reuse only the earlier audited span guard class, with no historical
    # evaluator imports, checkpoint reads, or invocation of its entry point.
    file = PARITY/"execution/run_frozen_parity.py"
    tree = ast.parse(checked(file,GUARD_SHA))
    nodes = [item for item in tree.body if isinstance(item,ast.ClassDef) and item.name=="ReadBoundary"]
    require(len(nodes)==1,"Audited span guard missing")
    scope = {"ROOT":ROOT,"UNITS":SCENES,"BoundaryError":ValueError,"Path":Path,"os":os,"sys":sys,
             "patch":patch,"contextmanager":contextmanager}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(file),"exec"),scope)
    return scope["ReadBoundary"](locks["scene_metadata"],raster)


def frozen_model(scene, row):
    _, _, bands, classes = SHAPES[scene]
    sys.path.insert(0,str(resolve_asset_path(ROOT/"src")))
    from lambda_mamba.models.centermamba_adapter import CenterMambaAdapter

    payload = tensor_zip(checked(row["frozen_checkpoint_path"],row["frozen_checkpoint_sha256"]))
    require(set(payload)=={"model","step","split_sha256"} and payload["step"]==STEPS
            and payload["split_sha256"]==row["split_semantic_sha256"],"Invalid original Frozen checkpoint")
    frozen = CenterMambaAdapter(in_features=bands,hidden_dim=64,num_classes=classes,softmax_mode="legacy_explicit")
    frozen.load_state_dict(payload["model"],strict=True)
    frozen.requires_grad_(False).eval()
    require(state_sha(frozen)==row["frozen_tensor_sha256_recorded"] and
            all(p.dtype==torch.float32 for p in frozen.parameters()),"Frozen state/dtype differs")
    return frozen


def read_clean_patches(scene, reader, guard):
    domain = defaultdict(set)
    for row,col in reader._coordinates["train"]:
        domain[int(row)].add(int(col))
    with guard.window(scene,"normalization",domain):
        mean,std=reader.training_statistics()
    raster = reader._cube
    row_axis = np.pad(np.arange(raster.shape[0]),(5,5),mode="reflect")
    col_axis = np.pad(np.arange(raster.shape[1]),(5,5),mode="reflect")
    patches = []
    for i in range(reader.count("val")):
        row,col = reader._center("val",i)
        allowed = {int(r):set(col_axis[col:col+11].tolist()) for r in row_axis[row:row+11]}
        with guard.window(scene,"val_patch",allowed):
            patches.append(reader.sample("val",i,SEED,"clean")["x"])
    return np.stack(patches), {"mean_fp32_sha256":array_sha(mean),"std_fp32_sha256":array_sha(std),
                               "wavelength_fp32_sha256":array_sha(reader._wave),
                               "train_coords_sha256":array_sha(reader._coordinates["train"].astype("<i4")),
                               "val_coords_sha256":array_sha(reader._coordinates["val"].astype("<i4")),
                               "reader_sha256":READER_SHA,
                               "normalization":"Original train centers FP64 mean/std floor 1e-6 cast FP32",
                               "patch":"Scoped original reflected 11x11, normalized FP32 BCHW, zero fill after normalization",
                               "cube_path":str(raster.path)}


def build_common_val(directory, scene, unit, model, adapter_type, guard, device):
    directory.mkdir(parents=True)
    reader = unit["reader"]
    clean, preprocessing = read_clean_patches(scene,reader,guard)
    row = unit["pair"]["D3"]
    manifest = {}
    for condition, meta in unit["meta"].items():
        arrays, input_sha = prepare_common_condition(model,adapter_type,clean,meta,reader._wave,BATCH,device)
        tensor_fields({k:torch.from_numpy(arrays[k]) for k in ("z","d","base","y")},len(clean),SHAPES[scene][3])
        provenance = preprocessing | {"frozen_tensor_sha256":row["frozen_tensor_sha256_recorded"],
                                       "split_semantic_sha256":row["split_semantic_sha256"],
                                       "label_archive_sha256":meta["label_archive_sha256"],
                                       "normalized_input_fp32_sha256":input_sha,
                                       "ordered_id_sha256":sha("\n".join(meta["ids"]).encode())}
        path = directory/f"{condition}.npz"
        manifest[condition] = persist_common(path,arrays,condition,row["frozen_checkpoint_sha256"],provenance)
    expected = {c:n for c,n in zip(conditions(scene),[SHAPES[scene][1]]*12)}
    require({c:len(v["ids"]) for c,v in unit["meta"].items()}==expected,"Incomplete common Val")
    write_json(directory/"manifest.json",manifest)
    return manifest


def runtime_device():
    require(torch.cuda.is_available() and torch.cuda.get_device_name(0)=="NVIDIA A40","Frozen CUDA:0 A40 unavailable")
    require(not torch.is_autocast_enabled() and not torch.is_autocast_cpu_enabled(),"Autocast was enabled")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    record={"python":sys.version,"numpy":np.__version__,"torch":str(torch.__version__),"cuda_build":torch.version.cuda,
            "gpu":torch.cuda.get_device_name(0),"cudnn":torch.backends.cudnn.version(),"frozen_device":"cuda:0",
            "matmul_allow_tf32":False,"cudnn_allow_tf32":True,"cudnn_deterministic":True,"cudnn_benchmark":False,
            "global_deterministic_algorithms":torch.are_deterministic_algorithms_enabled(),
            "fits":"CPU FP32 one thread","autocast":False,"batch_size":BATCH,
            "runner_sha256":sha(Path(__file__).read_bytes()),"freeze":FREEZE}
    return torch.device("cuda:0"),record


def arm_outcomes(directory, scene, unit, base, adapter_type, init):
    models, optimizers = make_pair(base.cpu(),adapter_type,init)
    paths = {a:directory/a for a in ARMS}
    for a,path in paths.items():
        path.mkdir(parents=True)
        before = state_sha(models[a].adapter)
        require(before==INITIAL_SHA,"Initial tensor hash differs before the first update")
        row = unit["pair"][a]
        write_json(path/"initialization.json",{"arm":a,"scene":scene,"initial_adapter_tensor_sha256":before,
            "optimizer_state_empty":not optimizers[a].state,"optimizer_defaults":optimizers[a].defaults,
            "descriptor":row["descriptor"],"batch_schedule_sha256":row["batch_schedule_sha256"],
            "source_frozen_sha256":row["frozen_checkpoint_sha256"],"source_train_cache_sha256":row["train_cache_sha256"],
            "expected_descriptor_sha256":row["train_arm_descriptor_sha256"],"freeze":FREEZE})
        with (path/"initial_adapter.pt").open("xb") as dest:
            torch.save(models[a].adapter.state_dict(),dest)
        write_json(path/"initial_file_sha256.json",{"sha256":sha((path/"initial_adapter.pt").read_bytes())})
    for arm, output in paths.items():
        with (output/"training.jsonl").open("x",encoding="utf-8") as trace:
            run = fit(models[arm],optimizers[arm],unit["train"],arm,unit["order"],SHAPES[scene][0],trace)
        require(run==expected_schedule(unit["pair"][arm]),"Actual fit budget or ordering differs")
        checkpoint = output/"adapter_step_4800.pt"
        with checkpoint.open("xb") as dest:
            torch.save({"adapter":models[arm].adapter.state_dict(),"optimizer":optimizers[arm].state_dict(),
                        "steps":STEPS,"arm":arm,"scene":scene,"protocol":PROTOCOL},dest)
        write_json(output/"complete.json",run | {"model_artifact_sha256":sha(checkpoint.read_bytes()),
                   "final_adapter_tensor_sha256":state_sha(models[arm].adapter)})
    return models


def evaluate_scene(out, scene, common_dir, common_manifest, models, device, scoring, rows):
    destination = out/"predictions"/scene
    destination.mkdir(parents=True)
    for model in models.values():
        model.to(device).eval()
    for condition in conditions(scene):
        source = common_dir/f"{condition}.npz"
        signature = common_manifest[condition]
        arrays = open_common(source,signature)
        predicted = eval_shared(models,arrays,device)
        row = condition_metrics(scene,condition,arrays["y"],predicted,SHAPES[scene][3],scoring)
        for arm in ("F0",*ARMS):
            row[f"{arm}_logits_sha256"] = array_sha(predicted[arm])
        row["common_val_sha256"] = signature["file_sha256"]
        with (destination/f"{condition}.npz").open("xb") as f:
            np.savez_compressed(f,y=arrays["y"],sample_ids=arrays["sample_ids"],mask=arrays["mask"],
                                common_sha256=signature["file_sha256"],**{arm:predicted[arm] for arm in ("F0",*ARMS)})
        require(sha(source.read_bytes())==signature["file_sha256"],"Shared Val changed on disk")
        rows.append(row)


def execute(permit_path):
    permit = authorization(permit_path)
    require(Path(__file__).resolve()==EXPERIMENT/"run_paired_ablation.py","Execute only the published entry point")
    start = EXPERIMENT/"versioned_runs"
    start.mkdir(exist_ok=True)
    require(start.resolve()==start and start.is_dir(),"Untrusted run parent")
    out = start/permit["run_id"]
    out.mkdir(exist_ok=False)
    write_json(out/"authorization_receipt.json",permit)
    rows=[]
    guard=None
    try:
        states,init,locks,reader_type,report = preflight()
        write_json(out/"preflight.json",report)
        device,rt = runtime_device()
        write_json(out/"runtime.json",rt)
        adapter_type = b4_type()
        scoring = metrics_function()
        guard = scoped_guard(locks,reader_type._Bsq)
        with guard.instrument():
            # Complete both common Frozen Val stages before the first optimizer step.
            common = {}
            frozen = {}
            for scene,unit in states.items():
                row=unit["pair"]["D3"]
                torch.manual_seed(SEED)
                frozen[scene]=frozen_model(scene,row).to(device)
                cache = out/"common_val"/scene
                signature=build_common_val(cache,scene,unit,frozen[scene],adapter_type,guard,device)
                require(state_sha(frozen[scene])==row["frozen_tensor_sha256_recorded"],"Frozen features changed state")
                common[scene]=cache,signature
                frozen[scene].cpu()
            for scene,unit in states.items():
                row=unit["pair"]["D3"]
                model=frozen[scene]
                adapters=arm_outcomes(out/"runs"/scene,scene,unit,model,adapter_type,init)
                evaluate_scene(out,scene,*common[scene],adapters,device,scoring,rows)
                require(state_sha(model)==row["frozen_tensor_sha256_recorded"],"Evaluation changed Frozen state")
                require(sha(resolve_asset_path(row["train_cache_path"]).read_bytes())==row["train_cache_sha256"],"Original cache changed")
                model.cpu()
        groups, decision=evaluation_summary(rows)
        write_csv(out/"condition_metrics.csv",rows)
        write_csv(out/"group_metrics.csv",groups)
        write_json(out/"access_audit.json",guard.records)
        historical_identity()
        write_json(out/"paired_decision.json",decision)
        print(json.dumps(decision,ensure_ascii=False),flush=True)
    except Exception as exc:
        if rows and not (out/"condition_metrics.csv").exists():
            write_csv(out/"condition_metrics.csv",rows)
        if guard is not None and not (out/"access_audit.json").exists():
            write_json(out/"access_audit.json",guard.records)
        write_json(out/"incomplete.json",{"status":"INCOMPLETE_PAIRED_COVERAGE","expected_condition_records":24,
                   "observed_condition_records":len(rows),"error":f"{type(exc).__name__}: {exc}"})
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run",action="store_true")
    modes.add_argument("--synthetic-test",action="store_true")
    modes.add_argument("--execute",action="store_true")
    parser.add_argument("--authorization",type=Path)
    args=parser.parse_args(argv)
    if args.authorization is not None and not args.execute:
        parser.error("--authorization is only for --execute")
    if args.execute and args.authorization is None:
        parser.error("--execute requires an independently issued authorization file")
    torch.set_num_threads(1)
    if args.execute:
        execute(args.authorization)
    elif args.dry_run:
        print(json.dumps(preflight()[-1],sort_keys=True))
    else:
        from test_paired_ablation_synthetic import run_synthetic_suite
        report=run_synthetic_suite()
        print(json.dumps(report,sort_keys=True))
        if report["status"]!="PASS":
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
