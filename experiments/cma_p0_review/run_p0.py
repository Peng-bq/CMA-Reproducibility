"""Audit, smoke and validation-only Pilot for the frozen CMA P0 review."""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root
import argparse
import copy
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

PROJECT = workspace_root()
ROOT = resolve_asset_path(PROJECT / 'experiments/cma_p0_review')
sys.path[:0] = [str(resolve_asset_path(PROJECT/'src')), str(resolve_asset_path(PROJECT/'scripts'))]
from p0_models import MechanismAdapter
from lambda_mamba.data.corruptions import FixedGridSpectralCorruptionDataset
from lambda_mamba.data.envi_dataset import EnviScene
from lambda_mamba.data.splits import load_split
from lambda_mamba.data.spatial_splits import audit_buffered_spatial_split
from lambda_mamba.engine.metrics import classification_metrics
from run_conditional_missingness_adapter import make_datasets, load_legacy_checkpoint
from run_phase10_sensor_response import load_yaml, make_loader, move_view, seed_everything

DEVICE = torch.device('cuda')
SEEDS = [20260911, 20260912, 20260913]
LAMBDAS = [.1, 1., 10.]
STEPS = 4800
torch.set_num_threads(1)

def read(path): return json.loads(resolve_asset_path(path).read_text())
def write(path, value):
    path=resolve_asset_path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    temp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with resolve_asset_path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def canonical(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def state_sha(model):
    h=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        h.update(name.encode()); h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def event(**kw):print(json.dumps(kw,sort_keys=True),flush=True)
def sources():
    p=read(resolve_asset_path(PROJECT/'final_evidence/jprs_revision/gate_decomposition_v1/gate_decomposition_training_manifest.json'))
    return [s for s in p['sources'] if s['scene']=='hanchuan' and s['fold']=='rep_fold_1']
def paths(source):return {k:resolve_asset_path(v['path']) for k,v in source['files'].items()}
def base_for(source, features, classes):
    model,p=load_legacy_checkpoint(paths(source)['clean_checkpoint'],in_features=features,hidden_dim=64,
      num_classes=classes,expected_split_sha256=source['split_sha256'],device=DEVICE)
    assert p['step']==4800
    for parameter in model.parameters():parameter.requires_grad_(False)
    model.eval(); return model
def new_model(base, method, seed):
    seed_everything(seed)
    return MechanismAdapter(copy.deepcopy(base),method).to(DEVICE)

def audit():
    all_sources=read(resolve_asset_path(PROJECT/'final_evidence/jprs_revision/gate_decomposition_v1/gate_decomposition_training_manifest.json'))['sources']
    inventory=[]
    for s in all_sources:
        inventory.append({k:s[k] for k in ['scene','fold','fold_seed','initialization','split_sha256']}|
                         {'files':{k:{'path':v['path'],'exists':resolve_asset_path(v['path']).is_file()} for k,v in s['files'].items()}})
    checked=[]
    for s in sources():
        hashes={k:{'observed':sha(v['path']),'expected':v['sha256']} for k,v in s['files'].items() if k in ['config_path','data_path','split_path','clean_checkpoint']}
        assert all(v['observed']==v['expected'] for v in hashes.values())
        checked.append({'seed':s['initialization'],'hashes':hashes})
    s=sources()[0]; p=paths(s); data=load_yaml(p['data_path']); config=load_yaml(p['config_path']); droot=resolve_asset_path(PROJECT/data['directory'])
    scene=EnviScene.open(droot/data['cube_header'],droot/data['cube_file'],droot/data['label_header'],droot/data['label_file'],scene_id=data['scene_id'],sensor_id=data['sensor_id'])
    split,metadata=load_split(p['split_path'],expected_digest=s['split_sha256'])
    split_audit=audit_buffered_spatial_split(scene.labels,split,patch_size=config['patch_size'],chebyshev_buffer=config['split']['chebyshev_buffer'])
    payload={'status':'PASS_FOR_SMOKE','git_commit':'UNAVAILABLE_NO_GIT_SNAPSHOT','torch':torch.__version__,
      'python':platform.python_version(),'cuda_available':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name(0),
      'source_inventory':inventory,'selected_source_hash_checks':checked,'spatial_audit':split_audit,
      'data_files':{key:{'path':str(droot/data[key]),'bytes':(droot/data[key]).stat().st_size,
                        'sha256':sha(droot/data[key]) if key!='cube_file' else 'NOT_HASHED_LARGE_RAW_CUBE'} for key in ['cube_header','cube_file','label_header','label_file']},
      'source_sha256':{str(p.relative_to(PROJECT)):sha(p) for directory in ['src','scripts','configs'] for p in (resolve_asset_path(PROJECT/directory)).rglob('*') if p.is_file() and p.suffix in ['.py','.yaml']},
      'historical_d3_clean_path':'MULTIPLY_ZERO_NOT_BYPASS','existing_ordinary':'D8 learned-gate, not B1','existing_soft':'D8 learned-gate KL lambda=1 T=2, no lambda sweep',
      'test_metrics_used':False}
    write(resolve_asset_path(ROOT/'audit_runtime.json'),payload);event(event='audit_complete',status=payload['status'],spatial=split_audit['minimum_cross_split_chebyshev_distance'])

def prepare(source):
    p=paths(source); config=load_yaml(p['config_path']); data=load_yaml(p['data_path']); seed=int(source['initialization'])
    split,_=load_split(p['split_path'],expected_digest=source['split_sha256'])
    seed_everything(seed)
    scene,_,mean,std,train,mixed,sets=make_datasets(config,data,seed,split_override=split)
    base=base_for(source,scene.cube.shape[-1],int(data['num_classes']))
    return config,data,base,train,mixed,sets

@torch.no_grad()
def cache_set(base, dataset, config, seed):
    features=[];descriptors=[];baselines=[];labels=[];ids=[];mask_digest=hashlib.sha256();first=None; full_diff=0.
    for batch in make_loader(dataset,config,shuffle=False,seed=seed):
        x,w,m,y=move_view(batch,DEVICE)
        if not torch.isfinite(x).all():raise FloatingPointError('nonfinite input')
        if (~m).any():assert torch.equal(x[~m],torch.zeros_like(x[~m]))
        z=base.forward_features(x); logits=base.classify_features(z)
        d=MechanismAdapter.descriptor(m,w).to(z.dtype)
        if not torch.isfinite(logits).all():raise FloatingPointError('nonfinite frozen logits')
        if first is None:
            first={k:v.detach().cpu() for k,v in [('x',x),('w',w),('m',m),('y',y)]}
            full_diff=float((base(x)-logits).abs().max())
        features.append(z.cpu());descriptors.append(d.cpu());baselines.append(logits.cpu());labels.append(y.cpu());ids+=batch['sample_id']
        mask_digest.update(m.cpu().numpy().tobytes())
    return {'z':torch.cat(features).to(DEVICE),'d':torch.cat(descriptors).to(DEVICE),'base':torch.cat(baselines).to(DEVICE),
      'y':torch.cat(labels).to(DEVICE),'ids':ids,'mask_sha256':mask_digest.hexdigest(),'first':first,'full_path_max_diff':full_diff}

def collect_train(base, train, config, seed):
    datasets=[train]+[FixedGridSpectralCorruptionDataset(train,corruption=s['type'],severity=s['severity'],seed=seed) for s in config['training_augmentations']]
    cache=[cache_set(base,d,config,seed) for d in datasets]
    result={k:torch.cat([c[k] for c in cache]) for k in ['z','d','base','y']}
    result['n']=len(train);result['views']=cache
    return result

def schedule(n, config, seed, steps):
    batches=[]; missing_count=0;g=torch.Generator().manual_seed(seed)
    # Recreate the existing runner's repeated identical shuffle each epoch.
    while len(batches)<steps:
        loader=DataLoader(range(n*40),batch_size=config['train']['batch_size'],shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(seed))
        for batch in loader:
            block=batch//n; view=torch.where(block<34,0,torch.where(block<37,1,2)); idx=view*n+batch%n
            batches.append(idx.to(DEVICE));missing_count+=int((view>0).sum())
            if len(batches)==steps:break
    return batches,missing_count

def objective(model, logits, d, teacher, y, budget, lam):
    missing=d[:,0]>0;clean=~missing
    losses=F.cross_entropy(logits,y,reduction='none')
    loss=losses.mean() if budget=='total_steps' else (losses*missing).mean()
    if model.method=='B3' and clean.any():
        loss=loss+lam*4.*F.kl_div(F.log_softmax(logits[clean]/2.,dim=1),F.softmax(teacher[clean]/2.,dim=1),reduction='batchmean')
    return loss

@torch.no_grad()
def evaluate_cache(model,cached,classes):
    outputs=[]
    for start in range(0,len(cached['y']),16):
        sl=slice(start,start+16);outputs.append(model.from_features(cached['z'][sl],cached['d'][sl],cached['base'][sl]))
    output=torch.cat(outputs)
    result=classification_metrics(cached['y'].cpu().numpy(),output.argmax(1).cpu().numpy(),classes)
    return {k:float(result[k]) for k in ['oa','aa','kappa']},output

def train_one(base,cache,batches,config,seed,method,budget,lam,output,steps):
    complete=output/'complete.json'
    if complete.exists():return read(complete)
    output.mkdir(parents=True,exist_ok=True)
    # Tiny 2k-parameter adaptation uses one CPU thread; frozen feature extraction
    # and all live inference use the same CUDA device. This avoids shared-GPU
    # launch contention without changing any method's optimization arithmetic.
    model=new_model(base,method,seed).cpu(); frozen_before=state_sha(model.backbone)
    cache={k:v.cpu() if torch.is_tensor(v) else v for k,v in cache.items()}
    batches=[b.cpu() for b in batches]
    run_config={'method':method,'budget':budget,'lambda':lam,'seed':seed,'steps':steps,'base_config':config,
      'frozen_initial_state_sha256':frozen_before,'initial_adapter_sha256':state_sha(model.adapter),
      'descriptor':'D3=[missing_ratio,segments/B,longest_run/B]','bottleneck':16,'trainable_parameters':model.trainable_count(),
      'runner_sha256':sha(Path(__file__)),'model_code_sha256':sha(Path(__file__).with_name('p0_models.py')),'adapter_training_device':'cpu_one_thread','frozen_extraction_device':'cuda'}
    run_hash=canonical(run_config);run_config['config_hash']=run_hash
    (output/'config.yaml').write_text(yaml.safe_dump(run_config,sort_keys=True))
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=float(config['train']['learning_rate']),weight_decay=float(config['train']['weight_decay']))
    total=missing=clean=updates=gradient_batches=0; digest=hashlib.sha256(); start=time.perf_counter();model.train()
    with (output/'progress.jsonl').open('w') as log:
        for step,idx in enumerate(batches,1):
            z,d,b,y=[cache[k][idx] for k in ['z','d','base','y']]
            optimizer.zero_grad(set_to_none=True);logits=model.from_features(z,d,b)
            loss=objective(model,logits,d,b,y,budget,lam)
            if not torch.isfinite(loss):raise FloatingPointError((method,step))
            if loss.requires_grad:
                loss.backward()
            else:
                # True bypass still receives the same AdamW time steps, including
                # zero-gradient momentum/decay steps on all-clean batches.
                for parameter in model.parameters():
                    if parameter.requires_grad:parameter.grad=torch.zeros_like(parameter)
            optimizer.step();updates+=1
            gradient_batches+=int(bool((d[:,0]>0).any()))
            m=d[:,0]>0;total+=len(y);missing+=int(m.sum());clean+=int((~m).sum());digest.update(idx.cpu().numpy().tobytes())
            if step%400==0 or step==steps:
                record={'step':step,'loss':float(loss.detach()),'samples':total,'missing_samples':missing,'updates':updates}
                log.write(json.dumps(record)+'\n');log.flush();event(event='train_progress',seed=seed,method=method,budget=budget,lam=lam,**record)
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    assert frozen_before==state_sha(model.backbone)
    assert not any(p.requires_grad for p in model.backbone.parameters())
    assert not any(m.training for m in model.backbone.modules())
    checkpoint=output/'checkpoint.pt'
    torch.save({'model':model.state_dict(),'method':method,'budget':budget,'lambda':lam,'seed':seed,'step':steps,'config_hash':run_hash},checkpoint)
    result={'status':'COMPLETE','method':method,'budget':budget,'lambda':lam,'seed':seed,'steps':steps,'optimizer_updates':updates,'batches_with_missing_gradient_exposure':gradient_batches,
      'total_samples':total,'missing_samples':missing,'clean_samples':clean,'clean_ce_active':budget=='total_steps' and method!='B4',
      'clean_kl_active':method=='B3','trainable_parameters':model.trainable_count(),'frozen_state_unchanged':True,
      'frozen_eval_mode':True,'batch_schedule_sha256':digest.hexdigest(),'elapsed_s':elapsed,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),
      'config_hash':run_hash,'initial_adapter_sha256':run_config['initial_adapter_sha256']}
    write(complete,result);return result

def load_trained(base,result):
    model=new_model(base,result['method'],result['seed'])
    model.load_state_dict(torch.load(result['checkpoint'],map_location=DEVICE)['model']);model.eval();return model

def clean_live(model,dataset,config,seed):
    diffs=[];flips=[];equal=[];rows=[];before=state_sha(model.backbone);calls=[]
    handle=model.adapter.register_forward_pre_hook(lambda mod,args:calls.append(len(args[0]))) if model.method!='F0' else None
    model.eval()
    with torch.no_grad():
        for batch in make_loader(dataset,config,shuffle=False,seed=seed):
            x,w,m,y=move_view(batch,DEVICE);base=model.backbone(x);out=model(x,m,w)
            diff=(base-out).abs().cpu();flip=(base.argmax(1)!=out.argmax(1)).cpu();eq=(base.view(torch.int32)==out.view(torch.int32)).all(1).cpu()
            diffs.append(diff);flips.append(flip);equal.append(eq)
            for sid,dd,ff,ee in zip(batch['sample_id'],diff,flip,eq):rows.append({'sample_id':sid,'max_abs_logit_diff':float(dd.max()),'top1_flip':int(ff),'bitwise_equal':bool(ee)})
    if handle:handle.remove()
    d=torch.cat(diffs);f=torch.cat(flips);e=torch.cat(equal)
    assert state_sha(model.backbone)==before
    return {'samples':len(f),'max_abs_logit_diff':float(d.max()),'p99_abs_logit_diff':float(torch.quantile(d.flatten(),.99)),
      'top1_flip_rate':float(f.float().mean()),'bitwise_equal':bool(e.all()),'adapter_calls_on_clean':len(calls)},rows

def smoke():
    if not (resolve_asset_path(ROOT/'audit_runtime.json')).exists():raise RuntimeError('Run audit first')
    output=resolve_asset_path(ROOT/'smoke');output.mkdir(exist_ok=True);source=sources()[0];seed=int(source['initialization'])
    config,data,base,train,mixed,sets=prepare(source);classes=int(data['num_classes']);cache=collect_train(base,train,config,seed)
    batches,missing=schedule(cache['n'],config,seed,12);val={n:cache_set(base,sets[n],config,seed) for n in ['clean','random_drop_30','contiguous_drop_20']}
    controls=[new_model(base,m,seed) for m in ['B1','B2','B3','B4']]
    assert all(all(torch.equal(a,b) for a,b in zip(controls[0].adapter.state_dict().values(),m.adapter.state_dict().values())) for m in controls[1:])
    parity=[]
    for model in controls:
        model.adapter[-1].weight.data.normal_(0,.01)
        first=cache['views'][1]['first'];x,w,m,y=[first[k].to(DEVICE) for k in ['x','w','m','y']]
        with torch.no_grad():
            direct=model(x,m,w);cached=model.from_features(cache['views'][1]['z'][:len(x)],cache['views'][1]['d'][:len(x)],cache['views'][1]['base'][:len(x)])
        diff=float((direct-cached).abs().max());assert diff<=1e-5
        parity.append({'method':model.method,'live_cache_max_abs_diff':diff})
    cma=new_model(base,'B4',seed); first=val['clean']['first'];x,w,m=[first[k].to(DEVICE) for k in ['x','w','m']]
    cma.adapter[-1].weight.data.fill_(float('nan'))
    with torch.no_grad():assert torch.equal(cma(x,m,w),base(x))
    sentinel={'nan_adapter_clean_bypass':True,'shared_initial_adapter_exact':True,'cache_live_parity':parity}
    results=[]
    for method in ['F0','B1','B2','B3','B4']:
        if method=='F0':model=new_model(base,method,seed);record={'method':method,'steps':0,'trainable_parameters':0}
        else:
            record=train_one(base,cache,batches,config,seed,method,'total_steps',1. if method=='B3' else 0.,output/method,12)
            model=load_trained(base,record)
        record['metrics']={name:evaluate_cache(model,c,classes)[0] for name,c in val.items()}
        record['clean_audit'],_=clean_live(model,sets['clean'],config,seed);results.append(record)
    assert results[-1]['clean_audit']['bitwise_equal'] and results[-1]['clean_audit']['adapter_calls_on_clean']==0
    write(output/'smoke_metrics.json',{'status':'PASS','scene':'hanchuan','fold':'rep_fold_1','seed':seed,'results':results,'checks':sentinel,
      'test_metrics_used':False,'steps':12,'not_for_method_selection':True,'split_sha256':source['split_sha256']})
    event(event='smoke_complete',status='PASS',output=str(output))

def pilot():
    smoke_result=read(resolve_asset_path(ROOT/'smoke/smoke_metrics.json'));assert smoke_result['status']=='PASS'
    assert read(resolve_asset_path(ROOT/'cache_training_parity.json'))['status']=='PASS'
    output=resolve_asset_path(ROOT/'pilot');output.mkdir(exist_ok=True)
    protocol={'stage':'PILOT_VALIDATION_ONLY','scene':'hanchuan','fold':'rep_fold_1','seeds':SEEDS,'steps':STEPS,'lambdas':LAMBDAS,
      'budgets':{'total_steps':'85/7.5/7.5; CE all rows (B4 clean constant, no gradient)',
                 'missing_exposure':'same exact 4800 mixed batches and missing sample exposure; CE missing rows only; B3 retains explicitly reported clean KL'},
      'lambda_selection':'max mean seen validation OA across three seeds; tie lower clean max logit drift, then lower lambda',
      'cache':'frozen eval features, batch16; same cache for all methods; no backbone updates; live parity smoke',
      'adapter_training_device':'CPU one thread for all methods; frozen extraction and live inference CUDA A40; explicit runtime deviation from original GPU training',
      'all_clean_optimizer_policy':'all methods receive AdamW step; B4 absent graph gets explicit zero grads without adapter execution, matching zero-gradient momentum/decay semantics',
      'test_access':False,'git_commit':'UNAVAILABLE_NO_GIT_SNAPSHOT',
      'source_sha256':{str(p.name):sha(p) for p in [Path(__file__),Path(__file__).with_name('p0_models.py')]},
      'statistical_unit':'one scene/fold; three seeds descriptive, not three independent scenes',
      'source_keys':[{k:s[k] for k in ['scene','fold','initialization','split_sha256']} for s in sources()]}
    protocol['config_hash']=canonical(protocol)
    if (output/'protocol.json').exists():assert read(output/'protocol.json')==protocol
    else:write(output/'protocol.json',protocol);(output/'protocol.yaml').write_text(yaml.safe_dump(protocol,sort_keys=True))
    selections={};all_results=[]
    for source in sources():
        seed=int(source['initialization']);config,data,base,train,mixed,sets=prepare(source);classes=int(data['num_classes'])
        cached=collect_train(base,train,config,seed);batches,missing=schedule(cached['n'],config,seed,STEPS)
        validation={n:cache_set(base,sets[n],config,seed) for n in ['clean','random_drop_30','contiguous_drop_20']}
        for budget in ['total_steps','missing_exposure']:
            for method,lam in [('B1',0.),('B2',0.),('B4',0.)]+[('B3',lam) for lam in LAMBDAS]:
                run=output/'runs'/str(seed)/budget/(method+f'_lambda_{lam:g}')
                record=train_one(base,cached,batches,config,seed,method,budget,lam,run,STEPS)
                model=load_trained(base,record)
                record['validation']={n:evaluate_cache(model,c,classes)[0] for n,c in validation.items()}
                with torch.no_grad():
                    _,out=evaluate_cache(model,validation['clean'],classes)
                    record['selection_clean_max_drift']=float((out-validation['clean']['base']).abs().max())
                record['scene']='hanchuan';record['fold']='rep_fold_1';record['split_sha256']=source['split_sha256'];record['protocol_hash']=protocol['config_hash'];record['git_commit']=protocol['git_commit']
                assert record['missing_samples']==missing
                write(run/'validation.json',record);all_results.append(record)
        del base,train,mixed,sets,cached,validation;torch.cuda.empty_cache()
    for budget in ['total_steps','missing_exposure']:
        candidates=[]
        for lam in LAMBDAS:
            group=[r for r in all_results if r['budget']==budget and r['method']=='B3' and r['lambda']==lam]
            score=float(np.mean([np.mean([r['validation'][n]['oa'] for n in ['random_drop_30','contiguous_drop_20']]) for r in group]))
            drift=float(np.mean([r['selection_clean_max_drift'] for r in group]));candidates.append({'lambda':lam,'seen_validation_oa':score,'clean_drift':drift})
        winner=sorted(candidates,key=lambda r:(-r['seen_validation_oa'],r['clean_drift'],r['lambda']))[0]
        selections[budget]={'selected_lambda':winner['lambda'],'candidates':candidates}
    seal={'status':'LAMBDA_SELECTED_WITH_VALIDATION_ONLY','selection':selections,'test_metrics_used':False,'protocol_hash':protocol['config_hash']}
    write(output/'lambda_selection.json',seal)
    write(output/'trained_runs.json',all_results)
    event(event='pilot_training_complete',selection=selections,total_training_runs=len(all_results))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['audit','smoke','pilot']);args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    try:globals()[args.action]()
    except Exception as error:
        import traceback
        write(resolve_asset_path(ROOT/(args.action+'_FAILED.json')),{'status':'FAILED','error':str(error),'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()
