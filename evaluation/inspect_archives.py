"""List or verify archived CSV files without recomputing any experimental metric."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--verify',action='store_true');a=p.parse_args()
    records=json.loads((ROOT/'results/index.json').read_text(encoding='utf-8'))
    if a.verify:
        for r in records:
            path=ROOT/r['file']
            assert hashlib.sha256(path.read_bytes()).hexdigest()==r['candidate_sha256'],r['file']
            with path.open(encoding='utf-8',newline='') as f:assert len(list(csv.DictReader(f)))==r['rows']
        print(json.dumps({'status':'PASS','historical_files_checked':len(records),'model_execution':False}))
    else:
        print(json.dumps([{k:r[k] for k in ('category','file','rows')} for r in records],indent=2))
if __name__=='__main__':main()
