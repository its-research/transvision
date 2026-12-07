import json,hashlib,sys
from pathlib import Path
from datetime import datetime,timezone
p=Path('/Users/lbin/transvision/docs/recover-before-fuse/seed2027-rerun-acceptance-20261008');sys.path.insert(0,str(p))
from forest_rank_inputs_candidate import load_rank_inputs
from aggregate_rank_receipts_candidate import aggregate
sha=lambda b:hashlib.sha256(b).hexdigest()
c=json.loads((p/'sequential-rank-execution-contract-v3-20261019.json').read_bytes());job=json.loads((p/'dispatch-binding.json').read_bytes())['jobs'][0];plan=job['plan'];assert sha(json.dumps(plan,sort_keys=True,separators=(',',':'),allow_nan=False).encode())==c['recipe_sha256']
manifest=json.loads((p/'original-input-bundle-manifest-20261019.json').read_bytes())
for item in manifest['files']:
 raw=Path(item['original_path']).read_bytes();assert len(raw)==item['bytes'] and sha(raw)==item['sha256']
base=Path('/Volumes/Data/test/recover-before-fuse')
_,_,_,groups,proof=load_rank_inputs(plan,base/'receipts/rbf-final-refit-three-seed-all-row-full-independent-numeric-acceptance-20261004.json',base/'artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed2027/events.json',rank=0,world=8)
paths=[];summaries=[]
for rank in range(8):
 root=p/f'rank{rank}-independent-readback-20261019';s=json.loads((root/'independent-summary.json').read_bytes());assert s['rank']==rank and s['rank_bytes_events_factors_verified'] and s['scratch_absent'];assert s['docker']['State']['ExitCode']==0 and not s['docker']['State']['Running']
 for name,digest in s['file_sha256'].items():assert sha((root/name).read_bytes())==digest
 t=json.loads((root/'output/terminal.json').read_bytes());assert t['input_proof']['reference_rows_by_sequence']==proof['reference_rows_by_sequence']
 summaries.append({'rank':rank,'path':str(root/'independent-summary.json'),'sha256':sha((root/'independent-summary.json').read_bytes())});paths.append(root/f'output/rank{rank}-verification.json')
verifier=sha((p/'verify_original_forest_rank_progress_candidate.py').read_bytes());extractor=sha((p.parent/'teacher-storage-candidate-20261014/stream_archive.py').read_bytes())
result=aggregate(paths,plan=plan,groups=groups,rows_by_sequence=proof['reference_rows_by_sequence'],registered_artifacts={f'replay-rank{x["rank"]}':x['artifact'] for x in c['ranks']},verifier_sha256=verifier,extractor_sha256=extractor)
result.update(checked_at=datetime.now(timezone.utc).isoformat(),task_id=c['task_id'],original_inputs_full_SHA_readback=True,input_proof=proof,independent_summary_bindings=summaries,aggregate_source_sha256=sha((p/'aggregate_rank_receipts_candidate.py').read_bytes()),scope='Actual eight-rank byte, event and factor coverage; full state/recovery semantics and paper metrics remain unaccepted')
out=p/'actual-eight-rank-cohort-coverage-20261019.json'
with out.open('x') as f:json.dump(result,f,indent=2)
print(json.dumps({k:result[k] for k in ['ranks','sequences','events','reference_rows','full_forest_accepted','paper_performance_complete']}))
