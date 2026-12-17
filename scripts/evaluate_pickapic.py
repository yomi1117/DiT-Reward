"""Recompute Pick-a-Pic accuracy from cached val/test pair-level scores."""
import argparse
import hashlib
import json
from pathlib import Path
from dit_reward.metrics import evaluate

def read(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    ids = [row['pair_id'] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate pair IDs")
    return rows

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation',required=True)
    parser.add_argument('--test',required=True)
    parser.add_argument('--grid-spacing', choices=['0.05','0.1'], default='0.05')
    parser.add_argument('--output',required=True)
    args = parser.parse_args()
    validation, test = read(args.validation), read(args.test)
    if {r['pair_id'] for r in validation}&{r['pair_id'] for r in test}:
        raise ValueError('Validation and test pair IDs overlap')
    count = 20 if args.grid_spacing == '0.05' else 10
    report = evaluate(validation,test,[i/count for i in range(count+1)])
    report['input_sha256'] = {key:hashlib.sha256(Path(value).read_bytes()).hexdigest()
        for key,value in [('validation',args.validation),('test',args.test)]}
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2,allow_nan=False))
