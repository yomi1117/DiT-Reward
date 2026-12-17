"""Resume pair inference from independent immutable batch files.

Input: JSON list with pair_id, prompt, path1/path2 and label_0/label_1.
For chosen/rejected datasets, omitted labels default to (1,0).
For Pick-a-Pic, original labels (including ties) must be explicit.
"""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from dit_reward.inference import DiTReward

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',required=True)
    parser.add_argument('--revision',required=True,help='Immutable Hugging Face 40-hex commit')
    parser.add_argument('--input',required=True)
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--batch-pairs',type=int,default=1)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--backbone')
    args=parser.parse_args()
    if args.batch_pairs<1 or len(args.revision)!=40 or any(c not in '0123456789abcdef' for c in args.revision):
        parser.error('Require a positive pair batch size and immutable 40-hex revision')
    source=Path(args.input)
    items=json.loads(source.read_text())
    if not isinstance(items,list) or not items:
        parser.error('Input must be a nonempty JSON list')
    ids=[row['pair_id'] for row in items]
    if len(ids)!=len(set(ids)):
        parser.error('Duplicate pair IDs')
    output=Path(args.output_dir)
    output.mkdir(parents=True,exist_ok=True)
    identity={'repository':args.repo,'revision':args.revision,
        'input_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'batch_pairs':args.batch_pairs,'seed':args.seed,'device':args.device}
    identity_path=output/'identity.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text())!=identity:
            raise ValueError('Resume identity mismatch; use a new output directory')
    else:
        with identity_path.open('x') as stream:
            json.dump(identity,stream,indent=2)
    scorer=None
    all_rows=[]
    for start in range(0,len(items),args.batch_pairs):
        batch=items[start:start+args.batch_pairs]
        path=output/f'batch-{start:08d}.json'
        batch_seed=args.seed+start
        if path.exists():
            cached=json.loads(path.read_text())
            if cached['seed']!=batch_seed or [r['pair_id'] for r in cached['rows']]!=[r['pair_id'] for r in batch]:
                raise ValueError('Cached batch differs from input')
            rows=cached['rows']
        else:
            if scorer is None:
                scorer=DiTReward.from_pretrained(args.repo,revision=args.revision,
                    backbone_path=args.backbone,device=args.device,verify_hashes=True)
            torch.manual_seed(batch_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(batch_seed)
            paths=[str((source.parent/row[key]).resolve()) for row in batch for key in ('path1','path2')]
            prompts=[row['prompt'] for row in batch for _ in range(2)]
            values=scorer.score(paths,prompts,batch_size=2*args.batch_pairs)
            rows=[{'pair_id':row['pair_id'],'label_0':row.get('label_0',1.0),
                'label_1':row.get('label_1',0.0),'score_0':values[2*i],'score_1':values[2*i+1]}
                for i,row in enumerate(batch)]
            temporary=path.with_suffix('.writing')
            temporary.write_text(json.dumps({'seed':batch_seed,'rows':rows},allow_nan=False))
            temporary.replace(path)
        all_rows.extend(rows)
        print(json.dumps({'completed_pairs':len(all_rows),'total_pairs':len(items)}),flush=True)
    raw=output/'scores.jsonl'
    serialized=''.join(json.dumps(row,allow_nan=False)+'\n' for row in all_rows)
    if raw.exists():
        if raw.read_text()!=serialized:
            raise ValueError('Merged score output differs from batch cache')
    else:
        with raw.open('x') as stream:
            stream.write(serialized)
