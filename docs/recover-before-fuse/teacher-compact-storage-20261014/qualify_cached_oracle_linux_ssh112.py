"""Six fixed synthetic cases, frozen Linux oracle and shared bounded adapter."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import qualify_cached_teacher_reader_linux_ssh112 as controls

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
REMOTE='/home/lbin/rbf-cached-oracle-integration-controls-v2-20261015'
SOURCES='/home/lbin/rbf-teacher-oracle-container-probe-20261015/source-freezes'
FIXTURES=HERE/'cached-oracle-integration-fixtures-v2-20261015'

CHECK=r'''
import importlib.util,types,sqlite3
from compact_teacher_cached_oracle_adapter_candidate import bind_compact_sqlite
manifest_path=root/'fixtures/manifest.json'
assert sha(manifest_path)==c['fixtures_manifest_sha256']
manifest=json.loads(manifest_path.read_bytes());assert len(manifest['cases'])==6
oracle_path=pathlib.Path('/Volumes/Data/test/recover-before-fuse/source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py')
assert sha(oracle_path)==manifest['oracle_sha256']
spec=importlib.util.spec_from_file_location('Linux_original_frozen_trajectory',oracle_path)
oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)
results=[]
for case in manifest['cases']:
 files=case['files'];legacy=root/'fixtures'/files['legacy.sqlite']['path'];compact=root/'fixtures'/files['compact.sqlite']['path']
 for name,path in [('legacy.sqlite',legacy),('compact.sqlite',compact)]:
  assert path.stat().st_size==files[name]['bytes'] and sha(path)==files[name]['sha256']
 original=oracle.verify_database(legacy,files['legacy.sqlite']['sha256'])
 with bind_compact_sqlite(compact,files['compact.sqlite']['sha256'],[(oracle,manifest['oracle_sha256'])]) as proxy:
  restored=oracle.verify_database(compact,files['compact.sqlite']['sha256'])
  cache=proxy.cache_info();assert cache['peak_payload_bytes']<=64*1024**2
 assert proxy.cache_info()['payload_bytes']==0 and oracle.sqlite3 is sqlite3
 for result in (original,restored):result.pop('elapsed_seconds');result.pop('database_sha256')
 assert original==restored
 expected=dict(case['expected_numeric_result']);actual=dict(original)
 # Cross-platform libm may change the reported worst residual by one ULP.
 # Both current-platform result dictionaries remain exactly equal; the
 # unchanged frozen per-row1e-8 assertions have already executed above.
 for value in (original,restored,expected):assert 0<=value['max_abs_error']<=1e-8
 expected.pop('max_abs_error');actual.pop('max_abs_error')
 assert actual==expected
 assert restored['events']==4 and restored['labels']>0 and restored['atol']==restored['rtol']==1e-8
 results.append({'case_index':case['case_index'],'all_numeric_result_fields_equal':True,'events':4,'labels':restored['labels'],'cache':cache})
case=manifest['cases'][0];entry=case['files']['compact.sqlite'];path=root/'fixtures'/entry['path']
modules=[types.SimpleNamespace(__file__=str(root/'job.py'),sqlite3=sqlite3) for _ in range(6)]
with bind_compact_sqlite(path,entry['sha256'],[(m,p['source_pins']['job.py']) for m in modules]) as proxy:
 for m in modules:
  db=m.sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
  key=db.execute('SELECT sha FROM main.priority_probe_witnesses ORDER BY sha LIMIT 1').fetchone()[0]
  size,payload=db.execute('SELECT raw_bytes,payload FROM priority_probe_witnesses WHERE sha=?',(key,)).fetchone()
  import zlib
  raw=zlib.decompress(payload);assert len(raw)==size and hashlib.sha256(raw).hexdigest()==key;db.close()
 shared=proxy.cache_info();assert shared['misses']==1 and shared['hits']==5
assert proxy.cache_info()['payload_bytes']==0 and all(m.sqlite3 is sqlite3 for m in modules)
assert 'torch' not in sys.modules and 'original_lossless_compaction' not in sys.modules
record={'status':'completed','kind':'Linux_cached_oracle_synthetic_transport_controls',
 'six_frozen_trajectory_cases':results,'shared_six_connection_cache':shared,
 'source_pins':p['source_pins'],'fixtures_manifest_sha256':c['fixtures_manifest_sha256'],
 'frozen_oracle_sha256':manifest['oracle_sha256'],'CPU_affinity':[2],
 'RAM_bytes':2*1024**3,'swap_bytes':0,'CUDA_disabled':True,'network_disabled':True,
 'memory_peak_bytes':int((cg/'memory.peak').read_text()),'tensor_execution':False,
 'real_dataset_verified':False,'full_numeric_retry_started':False,'scientific_acceptance':False}
raw=json.dumps(record,indent=2).encode();assert len(raw)<1024**2
(out/'controls.json').write_bytes(raw)
(out/'terminal.json').write_text(json.dumps({'status':'completed','result_sha256':hashlib.sha256(raw).hexdigest(),'scientific_acceptance':False}))
'''


def programs():
 old,supervisor,deploy=controls.programs();header=old[:old.index('import unittest')]
 for line in ('from range_sqlite_candidate import canonical,digest,http_range_fetcher\n',
              'from run_virtual_teacher_storage_qualification import qualify\n'):
  assert header.count(line)==1;header=header.replace(line,'')
 job=header+CHECK
 anchor=" '--volume',str(root)+':/job:ro'";assert supervisor.count(anchor)==1
 supervisor=supervisor.replace(anchor," '--volume',p['source_root']+':/Volumes/Data/test/recover-before-fuse/source-freezes:ro',\n"+anchor)
 anchor="'code_root':p['code_root']}";assert deploy.count(anchor)==1
 deploy=deploy.replace(anchor,"'code_root':p['code_root'],'source_root':p['source_root']}")
 for name,value in [('cached_oracle_job',job),('cached_oracle_supervisor',supervisor),('cached_oracle_deploy',deploy)]:compile(value,name,'exec')
 return job,supervisor,deploy


def main():
 output=HERE/'cached-oracle-Linux-v2-launch-20261015.json';assert not output.exists()
 job,supervisor,deploy=programs()
 contract=json.loads((HERE/'real-virtual-storage-contract-20261015.json').read_bytes())
 contract['scope']='six synthetic frozen-oracle transport cases only; no real numeric retry'
 contract['fixtures_manifest_sha256']=hashlib.sha256((FIXTURES/'manifest.json').read_bytes()).hexdigest()
 contract['resource_contract'].update(CPU_affinity=[2],wall_seconds=300,max_compact_bytes=4*1024**2,max_output_representations_bytes=64*1024**2)
 files={'job.py':job.encode(),'supervisor.py':supervisor.encode()}
 for name in ('compact_teacher_reader.py','compact_teacher_oracle_adapter.py','compact_teacher_cached_reader_candidate.py','compact_teacher_cached_oracle_adapter_candidate.py'):
  files['tools/event_track_v2x/'+name]=(ROOT/'tools/event_track_v2x'/name).read_bytes()
 for path in FIXTURES.rglob('*'):
  if path.is_file():files['fixtures/'+str(path.relative_to(FIXTURES))]=path.read_bytes()
 assert sum(map(len,files.values()))<=4*1024**2
 pins={name:hashlib.sha256(raw).hexdigest() for name,raw in files.items()}
 payload={'root':REMOTE,'code_root':controls.real.CODE_ROOT,'source_root':SOURCES,'contract':contract,'source_pins':pins,'request':{'source_pins':pins},'files':{n:{'data':base64.b64encode(raw).decode(),'sha256':pins[n]} for n,raw in files.items()}}
 run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -u -c '+shlex.quote(deploy)],input=json.dumps(payload),capture_output=True,text=True,timeout=30)
 record={'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,'source_pins':pins,'remote_root':REMOTE,'scientific_acceptance':False}
 with output.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
 print(json.dumps({'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,'remote_root':REMOTE}))
 if run.returncode:raise SystemExit(run.returncode)


if __name__=='__main__':main()
