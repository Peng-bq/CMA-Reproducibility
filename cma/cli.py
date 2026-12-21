"""Explicit external entry points; this module needs only the standard library."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from cma_paths import CODE_ROOT, workspace_root

TARGETS = {
 'centermamba': {'initialize':('scripts/descriptor_binary_final.py',['--initialize']), 'train':('scripts/descriptor_binary_final.py',['--train','d3']), 'evaluate':('scripts/descriptor_binary_final.py',['--evaluate','d3']), 'aggregate':('scripts/descriptor_binary_final.py',['--aggregate'])},
 'spectralformer': {a:('scripts/run_final_d3_cross_arch.py',['--arch','spectralformer','--mode',a]) for a in ['train','evaluate','aggregate']},
 'ssrn8': {a:('scripts/run_final_d3_cross_arch.py',['--arch','ssrn8','--mode',a]) for a in ['train','evaluate','aggregate']},
 'gate': {'train':('scripts/run_gate_decomposition_ablation.py',['--train','binary']), 'evaluate':('scripts/evaluate_gate_decomposition_ablation.py',['--evaluate','binary']), 'aggregate':('scripts/evaluate_gate_decomposition_ablation.py',['--aggregate'])},
 'main-comparison': {a:('scripts/evaluate_main_comparison_fixed_grid.py',['--'+a]) for a in ['evaluate','aggregate']},
 'soft-kl': {'train':('scripts/run_soft_preservation_baseline.py',['--train']), 'evaluate':('scripts/evaluate_soft_preservation_baseline.py',['--evaluate'])},
 'mask-error': {a:('scripts/evaluate_final_d3_mask_error_sensitivity.py',['--'+a]) for a in ['evaluate','aggregate']},
 'cross-summary': {'aggregate':('scripts/build_final_cross_backbone_summary.py',[])},
}

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def init_workspace(path, bundle=None):
    root = Path(path).expanduser().resolve()
    try:
        root.relative_to(CODE_ROOT)
        inside_checkout = True
    except ValueError:
        inside_checkout = False
    if inside_checkout:
        raise ValueError('Choose a separate workspace directory outside this checkout.')
    if root.exists() and any(root.iterdir()):
        raise ValueError('Workspace initialization requires an empty directory; existing files are never overwritten.')
    pending = []
    if bundle:
        bundle = Path(bundle).expanduser().resolve()
        for row in read(CODE_ROOT/'configs/runtime_metadata_requirements.json'):
            src = bundle / row['relative_path']
            if not src.is_file() or hashlib.sha256(src.read_bytes()).hexdigest() != row['sha256']:
                raise ValueError('Missing or changed metadata: '+row['relative_path'])
            pending.append((src, row['relative_path']))
        if (bundle/'local_paths.json').is_file():
            pending.append((bundle/'local_paths.json','local_paths.json'))
    root.mkdir(parents=True,exist_ok=True)
    for src in (CODE_ROOT/'configs').rglob('*.yaml'):
        pending.append((src, str(src.relative_to(CODE_ROOT))))
    for src, relative in pending:
        dst = root/relative
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst)
    (root/'.cma_workspace').write_text(json.dumps({'format':1,'purpose':'User-owned CMA experiment workspace'})+'\n',encoding='utf-8')
    return {'status':'CREATED','workspace':str(root),'metadata_bundle_loaded':bool(bundle),'files_copied':len(pending)}

def plan(target,action,root,extra):
    if action not in TARGETS[target]:
        raise ValueError(f'{target} supports: '+', '.join(TARGETS[target]))
    script, args = TARGETS[target][action]
    return [sys.executable,'-B',str(CODE_ROOT/script),*args,*extra]

def doctor(root):
    deps = {n:bool(importlib.util.find_spec(n)) for n in ['torch','numpy','scipy','sklearn','yaml','spectral','einops','tqdm']}
    missing = [r['relative_path'] for r in read(CODE_ROOT/'configs/runtime_metadata_requirements.json') if not (root/r['relative_path']).is_file()]
    assets = read(CODE_ROOT/'configs/asset_requirements.json')
    needed = sorted({r['relative_path'] for r in assets})
    present = sum((root/p).is_file() for p in needed)
    externals = {
        'CenterMamba':bool(os.environ.get('CMA_CENTERMAMBA_CODE')) and (Path(os.environ['CMA_CENTERMAMBA_CODE'])/'CenterMamba.py').is_file(),
        'SpectralFormer':bool(os.environ.get('CMA_SPECTRALFORMER_ROOT')) and (Path(os.environ['CMA_SPECTRALFORMER_ROOT'])/'vit_pytorch.py').is_file(),
        'HIIL':bool(os.environ.get('CMA_OPTIONAL_MODELS_DIR')) and (Path(os.environ['CMA_OPTIONAL_MODELS_DIR'])/'hiil.py').is_file(),
    }
    return {'status':'CHECKED','dependencies':deps,'workspace_initialized':(root/'.cma_workspace').is_file(),'missing_runtime_metadata':missing,'external_assets_present':present,'external_assets_required':len(needed),'external_backbones':externals,'scope':'Availability check only; no model execution or historical-training authentication.'}

def main(argv=None):
    p=argparse.ArgumentParser(description='CMA reproducibility candidate: explicit workspace and archived protocols.')
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('init-workspace',help='Create an empty external workspace; optionally stage original private metadata.')
    q.add_argument('path');q.add_argument('--metadata-bundle')
    q=sub.add_parser('doctor',help='Report installed dependencies and external asset availability.')
    q.add_argument('--workspace',type=Path,default=workspace_root())
    q=sub.add_parser('run',help='Dispatch a preserved experiment script. --dry-run does not import or execute it.')
    q.add_argument('target',choices=TARGETS);q.add_argument('action',choices=['initialize','train','evaluate','aggregate'])
    q.add_argument('--workspace',type=Path,required=True);q.add_argument('--dry-run',action='store_true')
    q.add_argument('--extra',nargs=argparse.REMAINDER,default=[],help='Arguments passed unchanged to the original script.')
    q=sub.add_parser('script',help='Access any preserved historical entry point without changing its CLI.')
    q.add_argument('path');q.add_argument('--workspace',type=Path,required=True);q.add_argument('--dry-run',action='store_true');q.add_argument('--extra',nargs=argparse.REMAINDER,default=[])
    q=sub.add_parser('archives',help='List historical result files; no model execution.')
    a=p.parse_args(argv)
    try:
        if a.command=='init-workspace':result=init_workspace(a.path,a.metadata_bundle)
        elif a.command=='doctor':result=doctor(a.workspace.expanduser().resolve())
        elif a.command=='archives':result=read(CODE_ROOT/'results/index.json')
        else:
            root=a.workspace.expanduser().resolve()
            if not (root/'.cma_workspace').is_file():raise ValueError('Initialize an empty workspace first with cma init-workspace.')
            if a.command=='run':cmd=plan(a.target,a.action,root,a.extra)
            else:
                script=(CODE_ROOT/a.path).resolve()
                if CODE_ROOT not in script.parents or script.suffix!='.py' or not script.is_file():raise ValueError('Choose a preserved Python script inside this checkout.')
                cmd=[sys.executable,'-B',str(script),*a.extra]
            if a.dry_run:result={'status':'PLANNED_NOT_EXECUTED','argv':cmd,'workspace':str(root)}
            else:
                env=os.environ.copy();env['CMA_WORKSPACE_ROOT']=str(root);env['PYTHONDONTWRITEBYTECODE']='1'
                directories=[CODE_ROOT,CODE_ROOT/'src',CODE_ROOT/'scripts',CODE_ROOT/'experiments/cma_p0_review']
                env['PYTHONPATH']=os.pathsep.join(map(str,directories))+os.pathsep+env.get('PYTHONPATH','')
                return subprocess.call(cmd,cwd=root,env=env)
        print(json.dumps(result,indent=2));return 0
    except (OSError,ValueError,KeyError) as exc:
        print(json.dumps({'status':'ERROR','message':str(exc)}),file=sys.stderr);return 2
