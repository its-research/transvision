"""Representative read microbenchmark; no teacher oracle or acceptance retry."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import profile_failed_numeric_witness_reads_ssh112 as prior

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
REMOTE='/home/lbin/rbf-weighted-witness-cache-profile-v2-20261015'

TAIL=r'''
 from compact_teacher_cached_reader_candidate import open_existing
 keys=sorted(counts,key=lambda k:(-counts[k]*sizes[k],k))[:3]
 assert all(sizes[k]<=16*1024**2 for k in keys)
 requests=keys*4;expected={};baseline_timings=[];cache_timings=[]
 def request(connection,key,results):
  a=time.perf_counter()
  size,payload=connection.execute('SELECT raw_bytes,payload FROM priority_probe_witnesses WHERE sha=?',(key,)).fetchone()
  b=time.perf_counter();raw=zlib.decompress(payload);value=json.loads(raw);d=time.perf_counter()
  canonical=json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode();e=time.perf_counter()
  assert len(raw)==size and hashlib.sha256(raw).hexdigest()==key and canonical==raw
  results.append({'sha256':key,'query_seconds':b-a,'decompress_and_parse_seconds':d-b,'canonical_seconds':e-d})
  return size,payload
 for key in requests:
  value=request(db,key,baseline_timings)
  if key in expected:assert value==expected[key]
  else:expected[key]=value
 with open_existing('/failed/state.sqlite',c['diagnostic_database_sha256'],max_cache_bytes=64*1024**2,max_cache_entries=1024) as cached:
  for key in requests:assert request(cached,key,cache_timings)==expected[key]
  cache_info=cached.rbf_witness_cache_info()
 assert cached.rbf_witness_cache_info()['payload_bytes']==0
 result={'status':'completed','kind':'size_weighted_retained_witness_query_cache_microbenchmark',
  'database_sha256':c['diagnostic_database_sha256'],'events_scanned':events,'audit_bytes':audit_bytes,
  'candidate_records':records,'selected_witnesses':[{'sha256':key,'raw_bytes':sizes[key],
     'recorded_references':counts[key],'size_weight':sizes[key]*counts[key]} for key in keys],
  'request_order':'three size-weighted keys, same order repeated four times; synthetic request trace',
  'request_count':len(requests),'legacy_payloads_byte_equal':True,'raw_SHA_and_canonical_bytes_equal':True,
  'baseline_timings':baseline_timings,'cache_timings':cache_timings,'cache_info':cache_info,
  'Linux_synthetic_controls_passed':6,'whole_oracle_speedup_established':False,
  'actual_oracle_access_trace_measured':False,'full_teacher_target_acceptance':False,
  'failed_numeric_attempt_retried':False,'scientific_acceptance':False,
  'memory_peak_bytes':int((cg/'memory.peak').read_text()),'CPU_affinity':[2],
  'RAM_bytes':2*1024**3,'swap_bytes':0,'CUDA_disabled':True,'network_disabled':True,
  'source_pins':p['source_pins']}
raw=json.dumps(result,indent=2).encode();assert len(raw)<1024**2
(out/'diagnostic.json').write_bytes(raw)
(out/'terminal.json').write_text(json.dumps({'status':'completed','result_sha256':hashlib.sha256(raw).hexdigest(),'scientific_acceptance':False}))
'''


def programs():
 old,supervisor,deploy=prior.programs()
 header=old[:old.index('from collections import Counter')]
 controls="""import unittest
suite=unittest.defaultTestLoader.loadTestsFromName('check_cached_teacher_reader_candidate.Controls')
assert suite.countTestCases()==6
result=unittest.TextTestRunner(verbosity=1).run(suite)
assert result.wasSuccessful()
"""
 prelude=prior.DIAG[:prior.DIAG.index(' candidates=sorted(')]
 # Changing temp_store after reader.connect drops its TEMP compatibility view.
 old_config=" db.execute('PRAGMA temp_store=MEMORY');db.execute('PRAGMA cache_size=-128')"
 new_config=" db.execute('PRAGMA cache_size=-128')\n assert db.execute(\"SELECT COUNT(*) FROM temp.sqlite_master WHERE type='view' AND name='priority_probe_witnesses'\").fetchone()[0]==1,'legacy TEMP view absent'"
 assert prelude.count(old_config)==1
 prelude=prelude.replace(old_config,new_config)
 job=header+controls+prelude+TAIL
 compile(job,'weighted_query_microbenchmark','exec')
 return job,supervisor,deploy


def main():
 output=HERE/'weighted-witness-cache-profile-v2-launch-20261015.json';assert not output.exists()
 job,supervisor,deploy=programs()
 storage=json.loads((HERE/'sequence0010-independent-storage-readback-20261015.json').read_bytes())
 contract=json.loads((HERE/'real-virtual-storage-contract-20261015.json').read_bytes())
 contract['scope']='read-only size-weighted witness query microbenchmark, not teacher target revalidation'
 contract['diagnostic_database_sha256']=storage['compact_database_sha256']
 contract['resource_contract'].update(CPU_affinity=[2],wall_seconds=300,max_compact_bytes=4*1024**2,max_output_representations_bytes=64*1024**2)
 paths=[ROOT/'tools/event_track_v2x/compact_teacher_reader.py',ROOT/'tools/event_track_v2x/compact_teacher_cached_reader_candidate.py',HERE/'check_cached_teacher_reader_candidate.py']
 files={str(path.relative_to(ROOT)):path.read_bytes() for path in paths}
 files.update({'job.py':job.encode(),'supervisor.py':supervisor.encode()});pins={n:hashlib.sha256(b).hexdigest() for n,b in files.items()}
 payload={'root':REMOTE,'code_root':prior.controls.real.CODE_ROOT,'database_root':prior.DATABASE_ROOT,'contract':contract,
          'source_pins':pins,'request':{'source_pins':pins},'files':{n:{'data':base64.b64encode(b).decode(),'sha256':pins[n]} for n,b in files.items()}}
 run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -u -c '+shlex.quote(deploy)],input=json.dumps(payload),capture_output=True,text=True,timeout=30)
 record={'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,'source_pins':pins,'remote_root':REMOTE,'failed_numeric_attempt_retried':False,'scientific_acceptance':False}
 with output.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
 print(json.dumps(record))
 if run.returncode:raise SystemExit(run.returncode)


if __name__=='__main__':main()
