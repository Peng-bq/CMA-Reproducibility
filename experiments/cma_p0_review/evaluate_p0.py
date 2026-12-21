"""Evaluate the selected validation-only Pilot, save raw logits and reports."""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root
import csv
import json
import time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import run_p0 as p
from evaluate_realistic_degradation_protocol import FixedWavelengthMaskDataset

OUT=p.ROOT/'pilot'

def csv_write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)

@torch.no_grad()
def latency(model,first):
    result={}
    model.eval()
    for batch_size in [1,16]:
        x,w,m=[first[k][:batch_size].to(p.DEVICE) for k in ['x','w','m']]
        for _ in range(3):model(x,m,w)
        times=[]
        for _ in range(10):
            torch.cuda.synchronize();start=time.perf_counter();model(x,m,w);torch.cuda.synchronize()
            times.append((time.perf_counter()-start)*1000)
        result[str(batch_size)]={'median_batch_ms':float(np.median(times)),'p99_batch_ms':float(np.percentile(times,99)),'repeats':10,'warmup':3}
    return result

def main():
    selection=p.read(OUT/'lambda_selection.json');protocol=p.read(OUT/'protocol.json');trained=p.read(OUT/'trained_runs.json')
    assert selection['status']=='LAMBDA_SELECTED_WITH_VALIDATION_ONLY'
    assert protocol['source_sha256']['run_p0.py']==p.sha(p.Path(p.__file__))
    assert protocol['source_sha256']['p0_models.py']==p.sha(p.Path(p.__file__).with_name('p0_models.py'))
    fairness=[]
    for seed in p.SEEDS:
        group=[r for r in trained if r['seed']==seed]
        assert len(group)==12
        assert len({r['batch_schedule_sha256'] for r in group})==1
        assert len({r['initial_adapter_sha256'] for r in group})==1
        assert len({r['missing_samples'] for r in group})==1
        assert all(r['steps']==4800 and r['optimizer_updates']==4800 and r['frozen_state_unchanged'] and r['frozen_eval_mode'] for r in group)
        assert all(r['trainable_parameters']==(2257 if r['method']=='B2' else 2176) for r in group)
        fairness.append({'seed':seed,'status':'PASS','schedule_sha256':group[0]['batch_schedule_sha256'],
          'initial_adapter_sha256':group[0]['initial_adapter_sha256'],'missing_samples':group[0]['missing_samples'],
          'optimizer_updates':4800,'training_runs':len(group)})
    p.write(OUT/'fairness_checks.json',{'status':'PASS','checks':fairness,'deviations':['B2 has 81 extra gate parameters','CPU cached-adapter training vs original CUDA','B3 has explicit additional clean KL exposure']})
    rows=[];clean_rows=[];run_rows=[];sample_rows=[];latencies=[]
    masks=p.read(p.PROJECT/'final_evidence/realistic_degradation/realistic_degradation_protocol_manifest.json')
    heldout=next(s for s in masks['scenes'] if s['scene_key']=='hanchuan')['conditions']
    p.write(OUT/'evaluation_protocol.json',{'split':'validation','test_access':False,'lambda_selection_sha256':p.sha(OUT/'lambda_selection.json'),
      'controlled':'original per-source-seed deterministic masks','heldout_manifest_sha256':p.sha(p.PROJECT/'final_evidence/realistic_degradation/realistic_degradation_protocol_manifest.json'),
      'clean_reference':'all 160 fixed validation centers, batch=16, same preprocessing and checkpoint','latency':'shared A40, synchronized wall-clock; not exclusive deployment benchmark',
      'statistics':'average seeds within fold, seed SD descriptive; one fold no inferential CI','evaluation_code_sha256':p.sha(Path(__file__))})
    for source in p.sources():
        seed=int(source['initialization']);config,data,base,train,mixed,sets=p.prepare(source);classes=int(data['num_classes'])
        families={'clean':'clean',**{s['name']:('seen' if s['split']=='seen' else 'unseen_severity') for s in config['evaluation']['corruptions']}}
        for spec in heldout:
            name=spec['degradation_condition'];sets[name]=FixedWavelengthMaskDataset(sets['clean'],spec['masked_band_indices_0_based'],name)
            family=spec['degradation_family'];families[name]='heldout_absorption_related' if family in ['atmospheric_absorption_style','absorption_adjacent'] else 'heldout_'+family
        cached={}
        for name,dataset in sets.items():
            cached[name]=p.cache_set(base,dataset,config,seed)
            p.event(event='evaluation_cache',seed=seed,condition=name,samples=len(dataset))
        for budget in ['total_steps','missing_exposure']:
            candidates=[{'method':'F0','seed':seed,'budget':budget,'lambda':0.,'steps':0,'trainable_parameters':0,'checkpoint':str(p.paths(source)['clean_checkpoint']),
                         'checkpoint_sha256':p.sha(p.paths(source)['clean_checkpoint']),'config_hash':protocol['config_hash'],'missing_samples':0,'total_samples':0,'optimizer_updates':0}]
            candidates += [r for r in trained if r['seed']==seed and r['budget']==budget and (r['method']!='B3' or r['lambda']==selection['selection'][budget]['selected_lambda'])]
            for record in candidates:
                method=record['method'];model=p.new_model(base,'F0',seed) if method=='F0' else p.load_trained(base,record)
                model.eval();clean,per_sample=p.clean_live(model,sets['clean'],config,seed)
                if method in ['F0','B4']:
                    assert clean['bitwise_equal'] and clean['max_abs_logit_diff']==0. and clean['adapter_calls_on_clean']==0
                model_metrics={}
                identity={'scene':'hanchuan','fold':'rep_fold_1','seed':seed,'budget':budget,'method':method,'lambda':record['lambda']}
                clean_rows.append({**identity,**clean})
                sample_rows += [{**identity,**sample} for sample in per_sample]
                for name,cache in cached.items():
                    metrics,logits=p.evaluate_cache(model,cache,classes);model_metrics[name]=metrics
                    frozen=p.classification_metrics(cache['y'].cpu().numpy(),cache['base'].argmax(1).cpu().numpy(),classes)
                    rows.append({**identity,'split':'validation','family':families[name],'condition':name,**metrics,
                                 'frozen_oa':frozen['oa'],'delta_oa_pp':100*(metrics['oa']-frozen['oa']),
                                 'samples':len(cache['y']),'mask_sha256':cache['mask_sha256'],'checkpoint':record['checkpoint'],'config_hash':record['config_hash']})
                    logdir=OUT/'logits'/str(seed)/budget/method;logdir.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(logdir/(name+'.npz'),logits=logits.cpu().numpy(),frozen_logits=cache['base'].cpu().numpy(),
                                        y=cache['y'].cpu().numpy(),sample_ids=np.asarray(cache['ids']),mask_sha256=cache['mask_sha256'])
                run_rows.append({**identity,'backbone':'CenterMamba','git_commit':'UNAVAILABLE_NO_GIT_SNAPSHOT','config_hash':record['config_hash'],
                   'checkpoint':record['checkpoint'],'checkpoint_sha256':record['checkpoint_sha256'],'split_sha256':source['split_sha256'],
                   'steps':record['steps'],'missing_samples':record['missing_samples'],'total_samples':record['total_samples'],
                   'optimizer_updates':record['optimizer_updates'],'trainable_parameters':record['trainable_parameters'],
                   'clean_oa':model_metrics['clean']['oa'],**clean,'test_metrics_used':False})
                # Representative one-seed end-to-end timing, identical device/input/batch.
                if seed==p.SEEDS[0] and budget=='total_steps':
                    latency_record={**identity,'clean':latency(model,cached['clean']['first']),
                      'random30':latency(model,cached['random_drop_30']['first']),
                      'adapter_linear_macs_per_missing_sample':0 if method=='F0' else 2096+(64 if method=='B2' else 0),
                      'backbone_macs':'NOT_MEASURED','shared_device_load':True}
                    latencies.append(latency_record);p.write(OUT/'metrics'/('latency_'+method+'.json'),latency_record)
                p.event(event='evaluated',seed=seed,budget=budget,method=method,clean=clean)
        del base,train,mixed,sets,cached;torch.cuda.empty_cache()
    csv_write(OUT/'runs.csv',run_rows);csv_write(OUT/'metrics/raw_results.csv',rows)
    csv_write(OUT/'clean_equivalence.csv',clean_rows);csv_write(OUT/'clean_per_sample.csv',sample_rows)
    p.write(OUT/'metrics/latency.json',latencies)
    # Seed means are descriptive; there is only one spatial fold.
    tradeoff=[]
    for budget in ['total_steps','missing_exposure']:
        for method in ['F0','B1','B2','B3','B4']:
            cr=[r for r in clean_rows if r['budget']==budget and r['method']==method]
            entry={'scene':'hanchuan','fold':'rep_fold_1','budget':budget,'method':method,
              'clean_drift_max':max(r['max_abs_logit_diff'] for r in cr),
              'clean_drift_seed_mean':float(np.mean([r['max_abs_logit_diff'] for r in cr])),
              'clean_flip_seed_mean':float(np.mean([r['top1_flip_rate'] for r in cr])),
              'clean_bitwise_all_seeds':all(r['bitwise_equal'] for r in cr)}
            for family in ['clean','seen','unseen_severity','heldout_absorption_related','heldout_spectral_edge','heldout_irregular_sensor_style']:
                vals=[];deltas=[]
                for seed in p.SEEDS:
                    group=[r for r in rows if r['budget']==budget and r['method']==method and r['seed']==seed and r['family']==family]
                    if group:
                        vals.append(float(np.mean([r['oa'] for r in group])));deltas.append(float(np.mean([r['delta_oa_pp'] for r in group])))
                entry[family+'_oa_mean']=float(np.mean(vals));entry[family+'_oa_seed_sd']=float(np.std(vals,ddof=1));entry[family+'_delta_oa_pp']=float(np.mean(deltas))
            tradeoff.append(entry)
    csv_write(OUT/'tradeoff.csv',tradeoff)
    plt.rcParams.update({'font.size':10})
    fig,axes=plt.subplots(2,2,figsize=(11,8),sharey=True)
    colors={'F0':'#666666','B1':'#d55e00','B2':'#cc79a7','B3':'#0072b2','B4':'#009e73'}
    for row,budget in enumerate(['total_steps','missing_exposure']):
        group=[r for r in tradeoff if r['budget']==budget]
        for col,(xkey,label) in enumerate([('clean_drift_seed_mean','Mean clean max logit drift'),('clean_flip_seed_mean','Mean clean top-1 flip (%)')]):
            ax=axes[row,col]
            for item in group:
                x=item[xkey]*(100 if col else 1);y=item['seen_oa_mean']*100
                ax.errorbar(x,y,yerr=item['seen_oa_seed_sd']*100,fmt='o',color=colors[item['method']],capsize=3)
                ax.annotate(item['method'],(x,y),xytext=(5,4 if item['method']!='F0' else -12),textcoords='offset points')
            ax.set_xlabel(label);ax.set_title(budget);ax.grid(alpha=.25)
        axes[row,0].set_ylabel('Seen validation OA (%)')
    fig.suptitle('HanChuan / rep_fold_1 / 3 seeds — Pilot validation only\nError bars: descriptive seed SD; no independent-fold CI',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.93));plot=OUT/'plots/clean_drift_missing_recovery.png';plot.parent.mkdir(exist_ok=True)
    fig.savefig(plot,dpi=180);fig.savefig(plot.with_suffix('.svg'));plt.close(fig)
    p.write(OUT/'evaluation_complete.json',{'status':'COMPLETE_VALIDATION_ONLY','runs':len(run_rows),'raw_rows':len(rows),'clean_reference_rows':len(sample_rows),
      'test_metrics_used':False,'conclusion':'NOT_READY','reason':'one selected pilot fold; no independent formal multi-fold/multi-scene evidence',
      'tradeoff':tradeoff})
    report(tradeoff,selection,run_rows)
    p.event(event='pilot_evaluation_complete',runs=len(run_rows),raw_rows=len(rows),conclusion='NOT_READY')

def report(tradeoff,selection,runs):
    lines=['# CMA P0 Pilot 报告','','**审计和 Smoke：PASS；Pilot：COMPLETE_VALIDATION_ONLY；正式结论：NOT_READY。**','',
      '本批固定 HanChuan / rep_fold_1 / 原初始化 seed 20260911、20260912、20260913。所有指标来自 160 个验证中心；没有读取测试集指标。Pilot 用于实现与选参，不是独立正式证据。',
      '', '## 方法与公平性','',
      'B1/B3/B4 共享同一 D3→16 瓶颈残差分支和每 seed 的相同初始权重，均为 2,176 个可训练参数；B2 额外含 81 个门控参数，共 2,257。冻结 B0/classifier 的参数和 BN/Dropout eval 状态已验证。',
      '冻结特征在 A40 提取；微型适配分支统一用单线程 CPU 训练，保持所有方法相同设备/精度/优化器。此项偏离原 GPU 训练已记录，不能称原 GPU 数值轨迹复现。实际混合 batch 的缓存/live 特征与梯度预检通过。',
      '两种预算都有 4,800 个相同 mixed batch 和相同缺失样本数。total_steps 对所有样本 CE；missing_exposure 仅缺失行 CE。B3 在两种预算中另有 clean KL。全 clean batch 仍统一执行 AdamW 零梯度动量/衰减步进；CMA 不执行适配器。',
      '', '## 验证集 λ 选择','']
    for budget,s in selection['selection'].items():lines.append(f"- {budget}: λ={s['selected_lambda']:g}；候选 0.1、1、10，T=2；仅按三 seed 的 seen 验证 OA 均值选择。")
    lines += ['', '## 原始结果（每行均为三 seed 的 fold 内描述性均值）','',
      'OA 单位为 %；ΔSeen 为相对对应 F0 的百分点；SD 仅反映初始化，不代表独立空间样本。完整逐 seed、逐条件 OA/AA/Kappa 在 metrics/raw_results.csv，逐样本 logits 在 logits/。','',
      '|预算|方法|Clean OA|Seen OA ± seed SD|ΔSeen pp|Unseen severity OA|Held-out absorption OA|Held-out edge OA|Held-out irregular OA|平均 clean 最大漂移|平均 flip %|',
      '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in tradeoff:
        lines.append(f"|{r['budget']}|{r['method']}|{100*r['clean_oa_mean']:.2f}|{100*r['seen_oa_mean']:.2f} ± {100*r['seen_oa_seed_sd']:.2f}|{r['seen_delta_oa_pp']:+.2f}|{100*r['unseen_severity_oa_mean']:.2f}|{100*r['heldout_absorption_related_oa_mean']:.2f}|{100*r['heldout_spectral_edge_oa_mean']:.2f}|{100*r['heldout_irregular_sensor_style_oa_mean']:.2f}|{r['clean_drift_seed_mean']:.6g}|{100*r['clean_flip_seed_mean']:.3f}|")
    lines += ['', '## 严格函数保持与计算','',
      '对每个 seed、每个预算的固定 clean reference set，直接调用完整原推理路径并逐样本比较。F0/B4 必须 max/p99 drift=0、flip=0、逐 bit 一致，且 B4 clean adapter 调用为零，否则评估脚本立即失败。此保证的实测范围是当前检查点、A40、batch16、相同预处理与 eval；未验证所有设备和浮点路径。',
      'latency.json 保存同一 A40、batch1/batch16、相同 clean/missing 输入、同步计时的单 seed 代表性结果。设备存在外部高负载，不能把该延迟当成独占部署基准。adapter 线性层 MACs：B1/B3/B4=2,096，B2=2,160；不包含 GELU、索引和完整 backbone，backbone MACs=NOT_MEASURED。',
      '', '## 运行量与未完成事项','']
    for budget in ['total_steps','missing_exposure']:
        group=[r for r in runs if r['budget']==budget and r['method']=='B4']
        lines.append('- '+budget+'：CMA 各 seed 的有效缺失样本量为 '+', '.join(f"{r['seed']}={r['missing_samples']}" for r in group)+'；优化器步进均 4,800。')
    lines += ['',
      '36 个适配训练运行包含 B3 λ 扫描；选定后输出 F0/B1/B2/B3/B4 × 两种预算 × 三 seed，共 30 条运行记录。不同预算不作为独立重复合并，Pilot 选参结果不与后续正式结果混作独立证据。',
      '首个 Pilot 尝试在修正 all-clean AdamW 步进前停止，保存在 pilot_attempt_v1_stopped/，完全排除于结果。',
      '首次 held-out 评估因把 scene 显示名误当 scene_key 而 FAILED（尚未推理）；已更正清单读取，失败状态和日志保存在 evaluation_attempt_v1_FAILED.*，最终完成状态另记 evaluation_complete.json。',
      'Git commit 不可用（服务器文件快照）；使用 source/config/checkpoint 哈希。原始 cube 仅记录路径/大小，GT 与头文件已哈希。测试集、其他场景/fold 的正式新机制矩阵、SSRN-8/SpectralFormer 扩展、P1/P2 均 NOT_RUN。',
      '', '## 结论','',
      '**NOT_READY**：当前证据完成实现检查与单 fold 选参，尚不能建立跨 fold/scene 的稳定恢复结论，也不能无证据宣称解决创新性质疑。是否进入 GO-A/GO-B/NO_GO 应依据独立正式 P0 配对结果；不得仅按本 Pilot 的 OA 排名预设赢家。',
      '', '## 复现命令','', '工作目录：`${CMA_WORKSPACE}`。', '',
      '```bash','/opt/conda/envs/lambda-mamba/bin/python experiments/cma_p0_review/run_p0.py audit',
      '/opt/conda/envs/lambda-mamba/bin/python experiments/cma_p0_review/smoke_runner_v1.py smoke',
      '/opt/conda/envs/lambda-mamba/bin/python experiments/cma_p0_review/verify_p0_cache.py',
      '/opt/conda/envs/lambda-mamba/bin/python experiments/cma_p0_review/run_p0.py pilot',
      '/opt/conda/envs/lambda-mamba/bin/python experiments/cma_p0_review/evaluate_p0.py','```','',
      '不要在已有结果目录盲目重跑 smoke；其 12 步运行脚本已保留原版本。Pilot 读取已完成 checkpoint，可恢复未完成的单元。所有新增输出限 experiments/cma_p0_review/。']
    (p.ROOT/'01_pilot_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__=='__main__':
    try:main()
    except Exception as error:
        import traceback
        p.write(OUT/'evaluation_FAILED.json',{'status':'FAILED','error':str(error),'traceback':traceback.format_exc()});raise
