"""Compare original vs isolated compact transport on 3 synthetic fixtures and 5 mutations."""
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime
import hashlib,importlib.util,json,tempfile
P=Path(__file__).resolve().parent;R=Path('/Volumes/Data/test/recover-before-fuse');ROOT=R/'artifacts/rbf-exclusive-teacher-initial-trajectory-Linux-CPU-controls-v1-20261002';SOURCE=R/'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py';COMPACTOR=R/'local-workspace/transvision/tools/event_track_v2x/compact_teacher_database.py'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(SOURCE)=='37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'
s=importlib.util.spec_from_file_location('fixture_compactor',COMPACTOR);compactor=importlib.util.module_from_spec(s);s.loader.exec_module(compactor)
s=importlib.util.spec_from_file_location('actual_frozen_trajectory_compact_fixture',SOURCE);oracle=importlib.util.module_from_spec(s);s.loader.exec_module(oracle)
s=importlib.util.spec_from_file_location('fixture_compact_bridge',P/'isolated_trajectory_bridge.py');bridge_module=importlib.util.module_from_spec(s);s.loader.exec_module(bridge_module)
matrix=json.loads((ROOT/'witness-matrix.json').read_text());acceptance=json.loads((ROOT/'acceptance.json').read_text());worker=P/'synthetic_compact_trajectory_worker.py';cases=[];rejections=[]
with tempfile.TemporaryDirectory(prefix='fixture-compact-oracle-',dir=P) as temp:
 root=Path(temp)
 def isolate(source,h):
  case=root/str(len(list(root.iterdir())));case.mkdir();compact=case/'compact.sqlite'
  storage=compactor.compact(source,compact,h,max_output_bytes=64*1024**2)
  assert storage['all_witness_raw_bytes_equal'] and storage['source_sha256']==h and sha(source)==h
  digest=storage['output_sha256'];assert sha(compact)==digest
  contract=case/'contract.json';contract.write_text(json.dumps({'fixture_only':True,'fixture_sha256':digest}));out=case/'out';out.mkdir()
  holder=SimpleNamespace(verify_database=oracle.verify_database)
  b=bridge_module.IsolatedTrajectory(holder,database=compact,database_sha=digest,contract_path=contract,contract_sha=sha(contract),manifest_sha='fixture-compact-manifest',worker_path=worker,worker_sha=sha(worker),output=out)
  with b.install():result=holder.verify_database(compact,digest)
  assert b.completed and holder.verify_database is oracle.verify_database and sha(source)==h and sha(compact)==digest
  return result,storage
 for e in matrix['cases']:
  x=e['database'];db=ROOT/'unpack/case-databases'/x['path'];h=sha(db);assert h==x['sha256'] and db.stat().st_size==x['bytes']
  direct=oracle.verify_database(db,h);isolated,storage=isolate(db,h)
  t1=direct.pop('elapsed_seconds');t2=isolated.pop('elapsed_seconds');assert direct.pop('database_sha256')==h and isolated.pop('database_sha256')==storage['output_sha256']
  assert direct==isolated
  cases.append({'key':e['key'],'source_sha256':h,'compact_sha256':storage['output_sha256'],'events':direct['events'],'labels':direct['labels'],'all_witness_raw_bytes_equal':True,'semantic_result_equal_excluding_database_sha_and_wall_time':True,'direct_seconds':t1,'isolated_seconds':t2})
 for e in acceptance['malformed_controls_refused']:
  db=ROOT/'mutations'/(e['control']+'.sqlite');h=sha(db);assert h==e['database_sha256']
  try:oracle.verify_database(db,h)
  except (AssertionError,ValueError,KeyError):pass
  else:raise AssertionError('original accepted mutation')
  try:isolate(db,h)
  except RuntimeError:pass
  else:raise AssertionError('compact isolated accepted mutation '+e['control'])
  assert sha(db)==h;rejections.append(e['control'])
assert len(cases)==3 and len(rejections)==5
out=P/'actual-compact-trajectory-synthetic-equivalence.json'
report={'at':datetime.now().astimezone().isoformat(),'cases':cases,'mutations_rejected_by_original_and_compact_isolated':rejections,'frozen_trajectory_sha256':sha(SOURCE),'synthetic_worker_sha256':sha(worker),'bridge_sha256':sha(P/'isolated_trajectory_bridge.py'),'candidate_cached_reader_sha256':'99e985781b8b3edaafe45ac2d310684ba5a28d057ac3d89496912796b07b23cd','original_adapter_sha256':'8fe811b32ba8a1e41813184a90f5eebb58335f06799affc7b485fb65ed24cdcb','original_input_fixtures_unchanged':True,'fixture_only':True,'actual_0030_not_executed':True,'production_linux_worker_not_executed':True,'scientific_acceptance':False}
with out.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
print(json.dumps({'path':str(out),'sha256':sha(out),'fixture_cases':len(cases),'mutations_rejected':len(rejections),'events':sum(x['events'] for x in cases),'labels':sum(x['labels'] for x in cases),'real0030_executed':False}))
