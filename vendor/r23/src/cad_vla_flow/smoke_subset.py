"""Bounded smoke data: read only selected manifest rows and audit their assets.

No global train/val/test admission traversal, aggregate report or job-index
scan is performed. Parent admission claims are provenance, not a fresh full
dataset validation. Cache-index metadata is streamed to locate selected IDs.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path

from cad_vla_flow import canonical_dataset as canonical

SCHEMA = "cad_vla_flow.bounded_smoke_subset.v1"


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def prefix_rows(path, limit):
    if limit<=0:raise ValueError('smoke subset row limits must be positive')
    rows=[]
    with Path(path).open('r',encoding='utf-8') as stream:
        while len(rows)<limit:
            line=stream.readline()
            if not line:break
            if not line.strip():continue
            row=json.loads(line)
            if not isinstance(row,dict):raise ValueError('smoke manifest row must be an object')
            rows.append(row)
    if not rows:raise ValueError(f'empty smoke subset: {path}')
    return rows


class JSONStream:
    """Incremental JSON decoding, retaining at most one index entry + a chunk."""
    def __init__(self,stream):self.stream=stream;self.buffer='';self.end=False;self.decoder=json.JSONDecoder()
    def fill(self):
        chunk=self.stream.read(8192)
        if not chunk:self.end=True
        self.buffer+=chunk
    def peek(self):
        self.buffer=self.buffer.lstrip()
        while not self.buffer and not self.end:self.fill();self.buffer=self.buffer.lstrip()
        if not self.buffer:raise ValueError('truncated cache index')
        return self.buffer[0]
    def expect(self,char):
        if self.peek()!=char:raise ValueError(f'cache index expected {char!r}')
        self.buffer=self.buffer[1:]
    def value(self):
        self.peek()
        while True:
            try:
                value,end=self.decoder.raw_decode(self.buffer)
                # Numbers may continue in the next chunk.
                if end==len(self.buffer) and not self.end:self.fill();continue
                self.buffer=self.buffer[end:];return value
            except json.JSONDecodeError:
                if self.end:raise
                self.fill()


def selected_index(path, sample_ids):
    path=Path(path).resolve();wanted=set(sample_ids);found={};header={};scanned=0
    with path.open('r',encoding='utf-8') as handle:
        stream=JSONStream(handle);stream.expect('{')
        while stream.peek()!='}':
            key=stream.value();stream.expect(':')
            if key=='entries':
                stream.expect('{')
                while stream.peek()!='}':
                    sample=stream.value();stream.expect(':');entry=stream.value();scanned+=1
                    if sample in wanted:
                        if sample in found:raise ValueError('duplicate selected cache ID')
                        if not isinstance(entry,dict) or not entry.get('path'):raise ValueError('invalid selected cache entry')
                        entry=copy.deepcopy(entry);entry['path']=str((path.parent/entry['path']).resolve());found[sample]=entry
                    if len(found)==len(wanted) and 'schema' in header:
                        return {**header,'row_count':len(found),'entries':found},scanned
                    if stream.peek()=='}':break
                    stream.expect(',')
                stream.expect('}')
            else:header[key]=stream.value()
            if stream.peek()=='}':break
            stream.expect(',')
    if wanted!=set(found):raise ValueError(f'missing smoke cache IDs: {sorted(wanted-set(found))}')
    if 'schema' not in header:raise ValueError('cache index schema missing')
    return {**header,'row_count':len(found),'entries':found},scanned


def _write_once(path,content):
    path=Path(path)
    if path.exists():
        if path.read_bytes()!=content:raise ValueError(f'existing smoke subset differs: {path}')
        return
    path.write_bytes(content)


def _json_bytes(value):return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()


def prepare_config(config,run):
    """Materialise train/val prefixes before launcher hashes or Dataset loads."""
    cfg=copy.deepcopy(config)
    if cfg.get('dense1088_run',{}).get('preset')!='smoke':return cfg
    data=cfg['data'];run=Path(run).resolve();out=run/'smoke_data';out.mkdir(parents=True,exist_ok=False)
    admission_path=Path(data['canonical_dataset_admission']).resolve()
    admission=canonical.read_json(admission_path)
    if admission.get('schema')!=canonical.CANONICAL_ADMISSION_SCHEMA or admission.get('status')!='PASS':
        raise ValueError('smoke requires an existing canonical PASS admission')
    canonical._validate_embedded_digest(admission,'admission_payload_sha256',label='smoke parent admission')
    receipt=dict(schema=SCHEMA,scope='selected_train_val_rows_only',full_dataset_revalidated=False,test_opened=False,
        parent_admission_path=str(admission_path),parent_admission_sha256=sha(admission_path),
        parent_manifest_claims=copy.deepcopy(admission['manifests']),selected={},cache_indices={})
    ids=set();seen=set()
    for split,limit in (('train',int(data['max_train_rows'])),('val',int(data['max_val_rows']))):
        parent=Path(data[split+'_manifest']).resolve()
        expected=admission['manifests'][split]
        if parent!=Path(expected['manifest_path']).resolve():raise ValueError(f'{split} source does not match parent admission')
        rows=prefix_rows(parent,limit)
        materialized=[]
        for row in rows:
            uid=canonical.transition_uid(row)
            if uid in seen:raise ValueError('duplicate/cross-split smoke transition')
            seen.add(uid)
            sample=str(row.get('sample_id') or row.get('transition_id') or '')
            if not sample:raise ValueError('smoke row has no sample ID')
            ids.add(sample)
            value=canonical._materialise_asset_paths(row,manifest_base=parent.parent)
            for key in ('canonical_job_pass_path','roundtrip_report_path','canonical_dataset_contract_path','canonical_dataset_admission_path'):
                if value.get(key):value[key]=str((parent.parent/value[key]).resolve())
            materialized.append(value)
        target=out/(split+'.jsonl')
        payload=''.join(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n' for row in materialized).encode()
        _write_once(target,payload)
        receipt['selected'][split]=dict(source_path=str(parent),path=str(target),rows=len(rows),sha256=sha(target),sample_ids=[str(r.get('sample_id') or r.get('transition_id')) for r in materialized])
        data[split+'_manifest']=str(target)
    for key in ('pointercad_brep_index','pointer_brep_topology_index'):
        if not data.get(key):continue
        parent=Path(data[key]).resolve();payload,scanned=selected_index(parent,ids)
        target=out/(key+'.json');_write_once(target,_json_bytes(payload))
        receipt['cache_indices'][key]=dict(source_path=str(parent),path=str(target),rows=len(payload['entries']),metadata_entries_scanned=scanned,sha256=sha(target))
        data[key]=str(target)
    # The test manifest is intentionally absent from smoke input bindings.
    data.pop('test_manifest',None)
    cfg['project']['require_canonical_dataset_admission']=True
    cfg['dense1088_run']['data_scope']=SCHEMA
    receipt_path=out/'subset.json';_write_once(receipt_path,_json_bytes(receipt))
    data['smoke_subset_receipt']=str(receipt_path)
    print(f"[SMOKE DATA] train={receipt['selected']['train']['rows']}, val={receipt['selected']['val']['rows']}, test=0; only selected sample assets will be validated",flush=True)
    return cfg


def validate_subset(config):
    """Validate only selected canonical PASS jobs; never load global reports."""
    if config.get('dense1088_run',{}).get('preset')!='smoke' or config['dense1088_run'].get('data_scope')!=SCHEMA:
        raise ValueError('subset admission is restricted to explicit bounded smoke runs')
    data=config['data'];receipt_path=Path(data['smoke_subset_receipt']);receipt=canonical.read_json(receipt_path)
    if receipt.get('schema')!=SCHEMA or data.get('test_manifest'):raise ValueError('invalid smoke subset scope')
    admission=canonical.read_json(Path(receipt['parent_admission_path']))
    if sha(receipt['parent_admission_path'])!=receipt['parent_admission_sha256']:raise ValueError('smoke parent admission changed')
    canonical._validate_embedded_digest(admission,'admission_payload_sha256',label='smoke parent admission')
    if admission.get('status')!='PASS' or admission['manifests']!=receipt['parent_manifest_claims']:raise ValueError('smoke admission claims changed')
    audited=[]
    for split,selected in receipt['selected'].items():
        path=Path(data[split+'_manifest']).resolve()
        if path!=Path(selected['path']).resolve() or sha(path)!=selected['sha256']:raise ValueError('smoke selected manifest changed')
        rows=prefix_rows(path,selected['rows']+1)
        if len(rows)!=selected['rows']:raise ValueError('smoke subset row count changed')
        for row in rows:
            pass_path=Path(row['canonical_job_pass_path']).resolve()
            if sha(pass_path)!=row['canonical_job_pass_sha256']:raise ValueError('selected PASS marker changed')
            payload=canonical.read_json(pass_path)
            sealed=canonical._verify_pass(pass_path.parent,payload)
            sealed=canonical._materialise_asset_paths(sealed,manifest_base=Path(payload['surrogate_manifest_path']).parent)
            if any(row.get(key)!=value for key,value in sealed.items()):raise ValueError('selected row differs from sealed sample')
            if canonical.transition_uid(row)!=canonical.transition_uid(sealed):raise ValueError('selected row/PASS identity mismatch')
            if payload['job_key']!=row['canonical_job_key']:raise ValueError('selected job key mismatch')
            if payload['roundtrip_report_sha256']!=row['roundtrip_report_sha256']:raise ValueError('selected report binding changed')
            if Path(row['roundtrip_report_path']).resolve()!=Path(payload['roundtrip_report_path']).resolve():raise ValueError('selected report path changed')
            if Path(row['canonical_dataset_admission_path']).resolve()!=Path(receipt['parent_admission_path']).resolve():raise ValueError('selected parent admission mismatch')
            if row.get('canonical_split')!=split:raise ValueError('selected canonical split mismatch')
            audited.append(canonical.transition_uid(row))
    for key,selected in receipt['cache_indices'].items():
        if Path(data[key]).resolve()!=Path(selected['path']).resolve() or sha(data[key])!=selected['sha256']:raise ValueError('selected BRep index changed')
    return dict(schema=SCHEMA,status='PASS',scope='selected_train_val_rows_only',full_dataset_revalidated=False,
        subset_receipt_sha256=sha(receipt_path),parent_admission_sha256=receipt['parent_admission_sha256'],
        selected_rows=len(audited),test_rows=0,selected=receipt['selected'])
