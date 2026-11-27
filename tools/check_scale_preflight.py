#!/usr/bin/env python3
"""Check four encoded GT actions through the real executor before scaled fitting."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from minimal_cad.data import configure_legacy
from minimal_cad.io import atomic_json

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    configure_legacy()
    from minimal_cad.sketch_targets import render_encoded_target
    from minimal_cad.probe_targets import inspect_steps
    args.output_dir.mkdir(parents=True,exist_ok=False)
    spec=json.loads((args.input_dir/'spec.json').read_text())
    proof=json.loads((args.input_dir/'prepared.json').read_text())
    if len(proof['rows']) > 4:
        raise ValueError('This is an explicit four-row preflight')
    results=[]
    for row in proof['rows']:
        item=torch.load(args.input_dir/row['split']/f"{row['row']:04d}.pt",map_location='cpu',weights_only=False)
        record=dict(metadata=item['metadata'],features={'pointer_mask':item['observation']['pointer_mask']})
        step,_=render_encoded_target(record,item['targets'],spec,
            args.output_dir/row['split']/f"{row['row']:04d}")
        check=inspect_steps({'target':item['metadata']['target_step'],'roundtrip':step},
            comparisons=[('target','roundtrip')])
        delta=check['comparisons']['target__roundtrip']['symmetric_difference_relative']
        results.append(dict(**row,relative_symmetric_difference=delta,inspection=check))
        atomic_json(args.output_dir/'progress.json',dict(records=results))
        if delta > 1e-6:
            raise ValueError(f'Encoded GT changes shape: {delta}')
    atomic_json(args.output_dir/'summary.json',dict(status='PASS',records=results,
        scope='GT_data_and_executor_roundtrip_not_model_accuracy'))
    print('GT_PREFLIGHT_PASS',flush=True)

if __name__=='__main__':
    main()
