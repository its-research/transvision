"""Read-only cost diagnosis of retained failure, never an acceptance retry."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import qualify_cached_teacher_reader_linux_ssh112 as controls

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
REMOTE='/home/lbin/rbf-failed-numeric-witness-profile-20261015'
DATABASE_ROOT='/home/lbin/rbf-teacher-sequence0010-numeric-20261015/output/verification/rbf-one-database-wlf3phtn'

DIAG=r'''
from collections import Counter
from contextlib import closing
import time,zlib
import compact_teacher_reader as reader
counts=Counter();audit_bytes=0;records=0;events=0
with closing(reader.connect('/failed/state.sqlite',c['diagnostic_database_sha256'])) as db:
 db.execute('PRAGMA temp_store=MEMORY');db.execute('PRAGMA cache_size=-128')
 coverage=db.execute('SELECT COUNT(*),SUM(raw_bytes),MAX(raw_bytes),SUM(LENGTH(payload)) FROM main.priority_probe_witnesses').fetchone()
 assert coverage[0]==24855
 for ordinal,length,audit in db.execute('SELECT ordinal,LENGTH(audit),audit FROM events ORDER BY ordinal'):
  assert ordinal==events and type(length) is int and 0<length<=64*1024**2
  value=json.loads(audit);audit_bytes+=length;events+=1
  for selection in value['allocation_trace']:
   for record in selection['allocation_training']['candidates']:
    probe=record['probe_witness'];counts[probe['before_sha256']]+=1;counts[probe['after_sha256']]+=1;records+=1
 assert events==124
 references=sum(counts.values());sizes={k:n for k,n in db.execute('SELECT sha,raw_bytes FROM main.priority_probe_witnesses')}
 assert set(counts)<=set(sizes)
 candidates=sorted((k for k in counts if sizes[k]<=16*1024**2),key=lambda k:(-counts[k],-sizes[k],k))[:2]
 samples=[]
 for key in candidates:
  stages=[]
  for repeat in range(2):
   a=time.perf_counter();raw=reader.decode(db._witness_source,key);b=time.perf_counter()
   value=json.loads(raw);d=time.perf_counter()
   canonical=json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode();e=time.perf_counter()
   assert canonical==raw and hashlib.sha256(raw).hexdigest()==key
   compressed=zlib.compress(raw,1);f=time.perf_counter()
   assert zlib.decompress(compressed)==raw
   stages.append({'repeat':repeat,'decode_seconds':b-a,'JSON_parse_seconds':d-b,'canonical_seconds':e-d,'legacy_compress_seconds':f-e})
   del raw,value,canonical,compressed
  samples.append({'witness_sha256':key,'raw_bytes':sizes[key],'recorded_before_after_references':counts[key],'stages':stages})
 result={'status':'completed','kind':'retained_failed_teacher_witness_read_cost_diagnostic',
  'database_sha256':c['diagnostic_database_sha256'],'events':events,'audit_bytes':audit_bytes,
  'candidate_records':records,'recorded_before_after_references':references,'unique_referenced_witnesses':len(counts),
  'recorded_reference_raw_bytes_with_repetition':sum(counts[k]*sizes[k] for k in counts),
  'unique_referenced_raw_bytes':sum(sizes[k] for k in counts),'witness_count':coverage[0],
  'all_witness_raw_bytes':coverage[1],'max_witness_raw_bytes':coverage[2],'stored_witness_payload_bytes':coverage[3],
  'source_control_flow_reads_each_record_before_and_after_twice':True,
  'source_control_flow_count_is_not_measured_runtime_call_count':True,
  'profile_sample_max_raw_bytes':16*1024**2,'profile_samples':samples,
  'sample_timings_not_whole_oracle_time_attribution':True,
  'oracle_or_teacher_target_verification_executed':False,'failed_attempt_retried':False,
  'source_pins':p['source_pins'],'memory_peak_bytes':int((cg/'memory.peak').read_text()),
  'CPU_affinity':[2],'RAM_bytes':2*1024**3,'swap_bytes':0,'CUDA_disabled':True,'network_disabled':True,
  'scientific_acceptance':False,'full_teacher_target_acceptance':False}
raw=json.dumps(result,indent=2).encode();assert len(raw)<1024**2
(out/'diagnostic.json').write_bytes(raw)
(out/'terminal.json').write_text(json.dumps({'status':'completed','result_sha256':hashlib.sha256(raw).hexdigest(),'scientific_acceptance':False}))
'''


def programs():
 old,supervisor,deploy=controls.programs()
 job=old[:old.index('import unittest')]+DIAG
 anchor=" '--volume',str(root)+':/job:ro'"
 assert supervisor.count(anchor)==1
 supervisor=supervisor.replace(anchor," '--volume',p['database_root']+':/failed:ro',\n"+anchor)
 anchor="'code_root':p['code_root']}"
 assert deploy.count(anchor)==1
 deploy=deploy.replace(anchor,"'code_root':p['code_root'],'database_root':p['database_root']}")
 anchor='assert shutil.disk_usage'
 index=deploy.index(anchor)
 gate=r'''failed=pathlib.Path(p['database_root']).parents[2]
assert not pathlib.Path('/proc/932801').exists(),'original numeric supervisor still active'
assert json.loads((failed/'supervisor-terminal.json').read_bytes())['returncode']==1
failure=json.loads((failed/'output/verification/failure.json').read_bytes())
assert failure['error_type']=='TimeoutError' and failure['error']=='original 4-hour CPU admission wall bound reached'
assert (pathlib.Path(p['database_root'])/'state.sqlite').stat().st_size==1039708160
assert shutil.disk_usage(root.parent).free>30*1024**3,'preserve existing storage scratch and reserves'
'''
 deploy=deploy[:index]+gate+deploy[index:]
 for name,source in [('diagnostic_job',job),('diagnostic_supervisor',supervisor),('diagnostic_deploy',deploy)]:compile(source,name,'exec')
 return job,supervisor,deploy


def main():
 output=HERE/'failed-numeric-witness-profile-launch-20261015.json';assert not output.exists()
 job,supervisor,deploy=programs()
 storage=json.loads((HERE/'sequence0010-independent-storage-readback-20261015.json').read_bytes())
 contract=json.loads((HERE/'real-virtual-storage-contract-20261015.json').read_bytes())
 contract['scope']='retained failure database read-only witness read cost diagnosis, not numerical acceptance'
 contract['diagnostic_database_sha256']=storage['compact_database_sha256']
 contract['resource_contract'].update(CPU_affinity=[2],wall_seconds=300,max_compact_bytes=4*1024**2,max_output_representations_bytes=64*1024**2)
 path=ROOT/'tools/event_track_v2x/compact_teacher_reader.py'
 files={'tools/event_track_v2x/compact_teacher_reader.py':path.read_bytes(),'job.py':job.encode(),'supervisor.py':supervisor.encode()}
 pins={n:hashlib.sha256(b).hexdigest() for n,b in files.items()}
 payload={'root':REMOTE,'code_root':controls.real.CODE_ROOT,'database_root':DATABASE_ROOT,'contract':contract,
          'source_pins':pins,'request':{'source_pins':pins},'files':{n:{'data':base64.b64encode(b).decode(),'sha256':pins[n]} for n,b in files.items()}}
 run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -u -c '+shlex.quote(deploy)],input=json.dumps(payload),capture_output=True,text=True,timeout=30)
 record={'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,'source_pins':pins,'remote_root':REMOTE,'failed_numeric_attempt_retried':False,'scientific_acceptance':False}
 with output.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
 print(json.dumps(record))
 if run.returncode:raise SystemExit(run.returncode)


if __name__=='__main__':main()
