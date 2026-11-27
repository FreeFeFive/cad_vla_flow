#!/usr/bin/env python3
"""Extract frozen R20-C features for the admitted samepart panel."""
from pathlib import Path
import copy, json, os, sys, fcntl
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from minimal_cad.data import DEFAULT_CHECKPOINT, DEFAULT_CONFIG, configure_legacy, load_source, frozen_features
from minimal_cad.io import atomic_json, digest, source_hashes
from tools.prepare_samepart128 import RUN
from tools.prepare_autonomous_cache import REMOVED_FEATURES

def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('3','GPU-9bcacdb0-d674-c6e1-1a75-c02c4e674b0'):
        raise RuntimeError('samepart cache requires physical GPU3')
    manifest=json.loads((RUN/'manifest.json').read_text())
    if manifest.get('status')!='COMPLETE': raise ValueError('panel generation incomplete')
    out=RUN/'cache'; out.mkdir(exist_ok=False)
    configure_legacy()
    config, receipt, vocab, _, _, _ = load_source(DEFAULT_CONFIG)
    device=torch.device('cuda:0')
    from minimal_cad.data import load_frozen_c
    with (Path('/tmp/cad_vla_minimal_gpu3.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        frontend, initialization=load_frozen_c(DEFAULT_CHECKPOINT,config,receipt,vocab,device)
        payload={'schema':'cad_sketch.frozen_c_cache.v1','spec':None,'initialization':initialization,
                 'provenance':manifest,'train':[],'val':[]}
        for split in ('train','val'):
            values=torch.load(RUN/f'{split}_prepared.pt',weights_only=False,map_location='cpu')
            for i, record in enumerate(values):
                features=frozen_features(frontend,record['observation'],device)
                for key in REMOVED_FEATURES: features.pop(key,None)
                payload[split].append({'features':features,'targets':record['targets'],'metadata':record['metadata']})
                if (i+1)%8==0: print(json.dumps({'event':'cached','split':split,'rows':i+1}),flush=True)
        # Spec is inherited from the old cache; cache identity is explicit.
        old=torch.load('/home/amax/LFM/cad_vla_flow_runs/cad_autonomous_real128_20260919_v1/cache128/cache.pt',weights_only=False,map_location='cpu')
        payload['spec']=copy.deepcopy(old['spec']); payload['spec']['samepart_panel']=manifest
        holdout=[]
        values=torch.load(RUN/'holdout_prepared.pt',weights_only=False,map_location='cpu')
        for i,record in enumerate(values):
            features=frozen_features(frontend,record['observation'],device)
            for key in REMOVED_FEATURES: features.pop(key,None)
            holdout.append({'features':features,'targets':record['targets'],'metadata':record['metadata']})
        del frontend; torch.cuda.empty_cache()
    with (out/'cache.pt').open('xb') as stream: torch.save(payload,stream)
    with (out/'holdout_cache.pt').open('xb') as stream: torch.save({'schema':payload['schema'],'spec':payload['spec'],'rows':holdout,'provenance':manifest},stream)
    atomic_json(out/'cache_report.json',{'status':'COMPLETE','train_count':len(payload['train']),'val_count':len(payload['val']),'holdout_count':len(holdout),
        'cache_sha256':digest(out/'cache.pt'),'holdout_sha256':digest(out/'holdout_cache.pt'),'source_cache_sha256':manifest['source_cache_sha256'],
        'initialization':initialization,'removed_features':list(REMOVED_FEATURES),'sources':source_hashes(ROOT)})
    print(json.dumps({'status':'COMPLETE','run':str(out),'train':len(payload['train']),'val':len(payload['val']),'holdout':len(holdout)}),flush=True)
if __name__=='__main__': main()
