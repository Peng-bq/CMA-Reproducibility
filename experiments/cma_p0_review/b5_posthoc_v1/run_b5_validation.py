"""B5 Pilot validation only. No optimizer, backward, training or test dataset."""

from cma_paths import workspace_root, resolve_asset_path, external_root
from pathlib import Path
import csv,hashlib,json,subprocess,sys,time
import numpy as np
import torch

P0=workspace_root()/'experiments/cma_p0_review'
sys.path.insert(0,str(P0))
import run_p0 as p
from b5_posthoc import PostHocBinaryBypass
from evaluate_realistic_degradation_protocol import FixedWavelengthMaskDataset

OUT=resolve_asset_path(P0/'b5_posthoc_v1')
PILOT=resolve_asset_path(P0/'pilot')
METHODS=['F0','B1','B4','B5']

def write(path,obj):
    path=resolve_asset_path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
def csvout(path,rows):
    path=resolve_asset_path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def gpu_state():
    try:return subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,memory.total,memory.used,utilization.gpu','--format=csv,noheader'],text=True).strip()
    except Exception as error:return str(error)
def compare(a,b):
    a=a.detach().cpu().contiguous();b=b.detach().cpu().contiguous();diff=(a-b).abs()
    return {'bitwise_equal':a.numpy().tobytes()==b.numpy().tobytes(),'max_abs_diff':float(diff.max()) if diff.numel() else 0.,
      'p99_abs_diff':float(torch.quantile(diff.flatten(),.99)) if diff.numel() else 0.,
      'different_logit_values':int((a!=b).sum()),'top1_disagreements':int((a.argmax(1)!=b.argmax(1)).sum()),'samples':len(a)}
def state_sha(model):return p.state_sha(model)
def metrics(y,output):return {k:float(v) for k,v in p.classification_metrics(y.numpy(),output.argmax(1).numpy(),16).items() if k in ['oa','aa','kappa']}

def routing_probe(models,first_clean,first_missing):
    b1=models['B1'];b5=models['B5'];records={}
    events=[]
    def hook(module,args):events.append(len(args[0]))
    h=b1.adapter.register_forward_pre_hook(hook)
    x,w,m=[first_clean[k].to(p.DEVICE) for k in ['x','w','m']]
    before=len(events);f0=models['F0'](x);out=b5(x,m,w)
    records['all_clean']={**compare(out,f0),'adapter_call_rows':events[before:]}
    assert not events[before:]
    # A fail-on-execution hook proves bypass without changing adapter weights.
    def forbidden(module,args):raise AssertionError('Adapter executed on complete batch')
    trap=b1.adapter.register_forward_pre_hook(forbidden)
    try:records['clean_adapter_execution_trap_passed']=bool(torch.isfinite(b5(x,m,w)).all())
    finally:trap.remove()
    xm,wm,mm=[first_missing[k].to(p.DEVICE) for k in ['x','w','m']]
    before=len(events);a=b1(xm,mm,wm);b=b5(xm,mm,wm)
    records['all_missing']={**compare(a,b),'adapter_call_rows':events[before:]}
    xx=torch.cat([x[:8],xm[:8]]);ww=torch.cat([w[:8],wm[:8]]);mask=torch.cat([m[:8],mm[:8]])
    before=len(events);out=b5(xx,mask,ww);calls=events[before:]
    reference=models['F0'](xx);ordinary=b1(xx,mask,ww)
    records['mixed']={'clean':compare(out[:8],reference[:8]),'missing_vs_unpartitioned_B1':compare(out[8:],ordinary[8:]),'adapter_call_rows':calls}
    assert calls==[8]
    h.remove()
    assert models['B5'].b1 is models['B1']
    assert [q.data_ptr() for q in b5.parameters()]==[q.data_ptr() for q in b1.parameters()]
    records['zero_added_parameters']=True
    return records

def benchmark(models,inputs,seed,budget):
    rows=[]
    for domain in ['clean','random_drop_30']:
        first=inputs[domain]
        for batch_size in [1,16]:
            x,w,m=[first[k][:batch_size].to(p.DEVICE) for k in ['x','w','m']]
            for method in METHODS:
                for _ in range(3):models[method](x) if method=='F0' else models[method](x,m,w)
            for iteration in range(20):
                # Balanced rotating order limits, but does not remove, load drift.
                order=METHODS[iteration%4:]+METHODS[:iteration%4]
                for method in order:
                    torch.cuda.synchronize();start=time.perf_counter_ns()
                    output=models[method](x) if method=='F0' else models[method](x,m,w)
                    torch.cuda.synchronize();elapsed=(time.perf_counter_ns()-start)/1e6
                    assert torch.isfinite(output).all()
                    rows.append({'seed':seed,'budget':budget,'method':method,'domain':domain,'batch_size':batch_size,
                      'iteration':iteration,'wall_batch_ms':elapsed})
    return rows

@torch.inference_mode()
def main():
    if (OUT/'evaluation_complete.json').exists():raise FileExistsError('Existing B5 evaluation; refusing overwrite')
    if (OUT/'run_manifest.json').exists():raise FileExistsError('Existing B5 run manifest; create a new version for reruns')
    OUT.mkdir(parents=True,exist_ok=True)
    pilot_protocol=p.read(PILOT/'protocol.json')
    assert all(p.sha(resolve_asset_path(P0/name))==digest for name,digest in pilot_protocol['source_sha256'].items())
    heldout_file=p.PROJECT/'final_evidence/realistic_degradation/realistic_degradation_protocol_manifest.json'
    heldout=next(s for s in p.read(heldout_file)['scenes'] if s['scene_key']=='hanchuan')['conditions']
    originals={str(path):p.sha(path) for path in (PILOT/'runs').glob('**/checkpoint.pt')}
    write(OUT/'run_manifest.json',{'scope':'HANCHUAN_REP_FOLD_1_PILOT_VALIDATION_ONLY','seeds':p.SEEDS,'budgets':['total_steps','missing_exposure'],
      'methods':METHODS,'new_training_steps':0,'optimizer_steps':0,'new_test_inference':False,
      'B5':'unchanged existing B1 checkpoint plus post-hoc binary inference bypass','mask_protocol_sha256':p.sha(heldout_file),
      'source_pilot_protocol_sha256':p.sha(PILOT/'protocol.json'),'code_sha256':{name:p.sha(Path(__file__).with_name(name)) for name in ['run_b5_validation.py','b5_posthoc.py']},
      'original_checkpoint_hashes':originals,'gpu_start':gpu_state(),'torch_version':torch.__version__,
      'timing':'all seeds and budgets; clean/random30; batch1/16; warmup3; 20 balanced-order wall timings per method; shared GPU'})
    condition_rows=[];pairs=[];clean_rows=[];latency=[];route_rows=[];provenance=[];historic=[]
    for source in p.sources():
        seed=int(source['initialization']);config,data,base,train,mixed,sets=p.prepare(source)
        families={'clean':'clean',**{s['name']:('seen' if s['split']=='seen' else 'unseen_severity') for s in config['evaluation']['corruptions']}}
        for spec in heldout:
            name=spec['degradation_condition'];sets[name]=FixedWavelengthMaskDataset(sets['clean'],spec['masked_band_indices_0_based'],name)
            family=spec['degradation_family'];families[name]='heldout_absorption_related' if family in ['atmospheric_absorption_style','absorption_adjacent'] else 'heldout_'+family
        budget_models={};initial_states={}
        for budget in ['total_steps','missing_exposure']:
            records={method:p.read(PILOT/'runs'/str(seed)/budget/(method+'_lambda_0')/'complete.json') for method in ['B1','B4']}
            for record in records.values():assert p.sha(record['checkpoint'])==record['checkpoint_sha256']
            b1=p.load_trained(base,records['B1']);b4=p.load_trained(base,records['B4']);b5=PostHocBinaryBypass(b1)
            models={'F0':base,'B1':b1,'B4':b4,'B5':b5}
            for model in models.values():model.eval()
            frozen=state_sha(base)
            assert state_sha(b1.backbone)==frozen and state_sha(b4.backbone)==frozen
            budget_models[budget]=models
            for method in ['B1','B4','B5']:initial_states[(budget,method)]=state_sha(models[method])
            for method in METHODS:
                cp=p.paths(source)['clean_checkpoint'] if method=='F0' else resolve_asset_path(records['B1' if method=='B5' else method]['checkpoint'])
                provenance.append({'seed':seed,'budget':budget,'method':method,'checkpoint':str(cp),'checkpoint_sha256':p.sha(cp),
                  'adapter_parameters':0 if method=='F0' else 2176,'B5_added_parameters':0 if method=='B5' else None,
                  'new_training_steps':0,'split_sha256':source['split_sha256']})
        first_inputs={}
        for condition,dataset in sets.items():
            arrays={budget:{m:[] for m in METHODS} for budget in budget_models};ys=[];ids=[];mask_hash=hashlib.sha256()
            adapter_calls={budget:{method:[] for method in ['B1','B4','B5']} for budget in budget_models}
            for batch in p.make_loader(dataset,config,shuffle=False,seed=seed):
                x,w,m,y=p.move_view(batch,p.DEVICE)
                assert torch.isfinite(x).all()
                if (~m).any():assert torch.equal(x[~m],torch.zeros_like(x[~m]))
                if condition not in first_inputs:first_inputs[condition]={key:value.detach().cpu() for key,value in [('x',x),('w',w),('m',m)]}
                frozen=base(x)
                for budget,models in budget_models.items():
                    arrays[budget]['F0'].append(frozen.cpu())
                    for method in ['B1','B4','B5']:
                        hook_target=models[method].b1.adapter if method=='B5' else models[method].adapter
                        def hook(module,args,budget=budget,method=method):adapter_calls[budget][method].append(len(args[0]))
                        handle=hook_target.register_forward_pre_hook(hook)
                        output=models[method](x,m,w);handle.remove()
                        assert torch.isfinite(output).all();arrays[budget][method].append(output.cpu())
                ys.append(y.cpu());ids+=batch['sample_id'];mask_hash.update(m.cpu().numpy().tobytes())
            truth=torch.cat(ys);digest=mask_hash.hexdigest()
            for budget,models in budget_models.items():
                logits={method:torch.cat(value) for method,value in arrays[budget].items()}
                pair={'seed':seed,'budget':budget,'condition':condition,'family':families[condition],
                  'B5_vs_B1':compare(logits['B5'],logits['B1']),'B5_vs_F0':compare(logits['B5'],logits['F0']),
                  'B5_vs_B4':compare(logits['B5'],logits['B4'])}
                pairs.append(pair)
                if condition=='clean':assert adapter_calls[budget]['B5']==[]
                for method in METHODS:
                    result=metrics(truth,logits[method]);identity={'scene':'hanchuan','fold':'rep_fold_1','seed':seed,'budget':budget,'method':method}
                    condition_rows.append({**identity,'condition':condition,'family':families[condition],'samples':len(truth),**result,'mask_sha256':digest})
                    if condition=='clean':
                        comparison=compare(logits[method],logits['F0'])
                        clean_rows.append({**identity,'clean_oa':result['oa'],'clean_aa':result['aa'],'clean_kappa':result['kappa'],
                          'clean_max_abs_logit_diff':comparison['max_abs_diff'],'clean_p99_abs_logit_diff':comparison['p99_abs_diff'],
                          'clean_flip_count':comparison['top1_disagreements'],'clean_flip_rate':comparison['top1_disagreements']/len(truth),
                          'clean_bitwise_equal':comparison['bitwise_equal'],'clean_adapter_calls':0 if method=='F0' else len(adapter_calls[budget][method])})
                    target=OUT/'logits'/str(seed)/budget/method;target.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(target/(condition+'.npz'),logits=logits[method].numpy(),frozen_logits=logits['F0'].numpy(),
                      y=truth.numpy(),sample_ids=np.asarray(ids),mask_sha256=digest)
                    if method!='B5':
                        old_file=PILOT/'logits'/str(seed)/budget/method/(condition+'.npz')
                        with np.load(old_file) as old:
                            assert np.array_equal(old['y'],truth.numpy()) and np.array_equal(old['sample_ids'],np.asarray(ids)) and str(old['mask_sha256'])==digest
                            diff=np.abs(old['logits']-logits[method].numpy())
                            historic.append({**identity,'condition':condition,'max_abs_diff_from_archived_logits':float(diff.max()),
                              'top1_disagreements_from_archive':int((old['logits'].argmax(1)!=logits[method].argmax(1).numpy()).sum())})
                p.event(event='b5_condition_complete',seed=seed,budget=budget,condition=condition,clean_bypass=condition=='clean',
                  B5_B1_max_diff=pair['B5_vs_B1']['max_abs_diff'],B5_CMA_prediction_difference=pair['B5_vs_B4']['top1_disagreements'])
        for budget,models in budget_models.items():
            route_rows.append({'seed':seed,'budget':budget,'probes':routing_probe(models,first_inputs['clean'],first_inputs['random_drop_30'])})
            latency+=benchmark(models,first_inputs,seed,budget)
            assert all(initial_states[(budget,method)]==state_sha(models[method]) for method in ['B1','B4','B5'])
        del base,train,mixed,sets,budget_models,first_inputs;torch.cuda.empty_cache()
    assert all(p.sha(path)==digest for path,digest in originals.items())
    csvout(OUT/'condition_metrics.csv',condition_rows);csvout(OUT/'clean_metrics.csv',clean_rows);csvout(OUT/'latency_samples.csv',latency)
    csvout(OUT/'archived_output_reconciliation.csv',historic)
    write(OUT/'pairwise_logit_checks.json',pairs);write(OUT/'routing_probes.json',route_rows);write(OUT/'checkpoint_provenance.json',provenance)
    missing=[r for r in pairs if r['condition']!='clean'];clean=[r for r in pairs if r['condition']=='clean']
    summary={'status':'COMPLETE_VALIDATION_ONLY','conditions':len(condition_rows),'selected_runs':len(clean_rows),'test_inference':False,
      'training_steps':0,'checkpoint_files_unchanged':len(originals),'weights_and_buffers_unchanged':True,
      'B5_B1_missing_bitwise_all':all(r['B5_vs_B1']['bitwise_equal'] for r in missing),
      'B5_B1_missing_max_abs_diff':max(r['B5_vs_B1']['max_abs_diff'] for r in missing),
      'B5_B1_missing_prediction_disagreements':sum(r['B5_vs_B1']['top1_disagreements'] for r in missing),
      'B5_B1_missing_comparisons':sum(r['B5_vs_B1']['samples'] for r in missing),
      'B5_F0_clean_bitwise_all':all(r['B5_vs_F0']['bitwise_equal'] for r in clean),
      'B5_F0_clean_max_abs_diff':max(r['B5_vs_F0']['max_abs_diff'] for r in clean),
      'B5_F0_clean_comparisons':sum(r['B5_vs_F0']['samples'] for r in clean),'gpu_end':gpu_state()}
    write(OUT/'evaluation_complete.json',summary);p.event(event='b5_complete',**summary)

if __name__=='__main__':
    try:main()
    except Exception as error:
        import traceback
        write(OUT/'evaluation_FAILED.json',{'status':'FAILED','error':str(error),'traceback':traceback.format_exc()});raise
