"""Low-cost packaging/configuration/provenance checks; no model execution."""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import yaml

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path);a=p.parse_args()
    checks={};failures=[]
    def check(value,context):
        if not value:failures.append(context)
    py=list(ROOT.rglob('*.py'))
    for path in py:
        try:compile(path.read_text(encoding='utf-8'),str(path),'exec')
        except SyntaxError as exc:failures.append(str(path.relative_to(ROOT))+': '+str(exc))
    checks['python_syntax_files']=len(py)
    configs=list(ROOT.rglob('*.yaml'))+list(ROOT.rglob('*.yml'))+[ROOT/'CITATION.cff']
    for path in configs:
        try:check(isinstance(yaml.safe_load(path.read_text(encoding='utf-8')),dict),'config mapping '+str(path.relative_to(ROOT)))
        except yaml.YAMLError as exc:failures.append(str(path.relative_to(ROOT))+': '+str(exc))
    checks['parsed_configuration_files']=len(configs)
    with (ROOT/'SOURCE_FILE_MAPPING.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    checked=0
    for row in rows:
        rel=row['candidate_relative_path'];expected=row['candidate_sha256']
        if not rel or not expected:continue
        path=ROOT/rel
        check(path.is_file(),'mapped path missing '+rel)
        if path.is_file():check(hashlib.sha256(path.read_bytes()).hexdigest()==expected,'mapped hash '+rel)
        checked+=1
    checks['source_mapping_hash_checks']=checked
    preservation=json.loads((ROOT/'docs/source_preservation.json').read_text(encoding='utf-8'))
    for row in preservation:
        for rel in row['candidate_files']:
            tree=ast.parse((ROOT/rel).read_text(encoding='utf-8'))
            node=next(n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==row['object'])
            actual=hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
            check(actual==row['original_AST_sha256'],'scientific source preservation '+rel+'::'+row['object'])
    checks['unchanged_scientific_objects']=len(preservation)
    for row in json.loads((ROOT/'results/manuscript_table_index.json').read_text(encoding='utf-8')):
        check(hashlib.sha256((ROOT/row['file']).read_bytes()).hexdigest()==row['source_content_sha256'],'manuscript table transcription '+row['file'])
    archives=json.loads((ROOT/'results/index.json').read_text(encoding='utf-8'))
    for row in archives:
        check(hashlib.sha256((ROOT/row['file']).read_bytes()).hexdigest()==row['candidate_sha256'],'archive hash '+row['file'])
        if not row['excluded_private_path_columns']:
            check(row['candidate_sha256']==row['source_sha256'],'unchanged archive origin '+row['file'])
    checks['existing_CSV_archives']=len(archives)
    tables=json.loads((ROOT/'results/manuscript_table_index.json').read_text(encoding='utf-8'))
    check([t['paper_table'] for t in tables]==list(range(1,16)),'15 manuscript tables')
    checks['manuscript_table_records']=len(tables)
    for path in ROOT.rglob('*'):
        if not path.is_file() or any(x in path.parts for x in ['.git','__pycache__']) or path.suffix=='.pyc':continue
        if any(x.endswith('.egg-info') for x in path.parts):continue
        check(path.suffix.lower() not in {'.pt','.pth','.ckpt','.npz','.npy','.mat','.img','.hdr','.pem','.key','.dll','.pyd','.so'},'restricted asset copied '+str(path.relative_to(ROOT)))
        if path.suffix.lower() not in {'.py','.md','.json','.csv','.yaml','.yml','.toml','.txt','.cff','.tex'}:continue
        text=path.read_text(encoding='utf-8-sig')
        private_root='/'+'107552504960/'
        private_ip='218.195'+'.247.242'
        check(private_root not in text and private_ip not in text,'private locator '+str(path.relative_to(ROOT)))
        check(not re.search('BEGIN '+ 'PRIVATE KEY',text),'private key '+str(path.relative_to(ROOT)))
    checks['candidate_asset_boundary']='checked no bundled data/weights/extensions/private access locators'
    for rel in ['CenterMamba-main/code/CenterMamba.py','third_party/IEEE_TGRS_SpectralFormer-main/vit_pytorch.py','src/lambda_mamba/models/hiil.py']:
        check(not (ROOT/rel).exists(),'excluded implementation '+rel)
    check((ROOT/'licenses/SSRN-MIT.txt').is_file(),'SSRN license notice')
    result={'category':'Newly executed smoke-test results','scope':'Packaging/configuration/provenance only','status':'PASS' if not failures else 'FAIL','checks':checks,'failures':failures,'formal_model_execution':False}
    text=json.dumps(result,indent=2)+'\n'
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(text,encoding='utf-8')
    print(text,end='');return bool(failures)
if __name__=='__main__':raise SystemExit(main())
