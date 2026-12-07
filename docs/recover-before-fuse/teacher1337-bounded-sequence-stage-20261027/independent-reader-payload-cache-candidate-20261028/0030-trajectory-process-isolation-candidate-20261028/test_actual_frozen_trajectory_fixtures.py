"""Exact frozen oracle, original vs isolated, on 3 synthetic fixtures and 5 mutations."""
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime
import hashlib,importlib.util,json,tempfile
P=Path(__file__).resolve().parent;R=Path('/Volumes/Data/test/recover-before-fuse');ROOT=R/'artifacts/rbf-exclusive-teacher-initial-trajectory-Linux-CPU-controls-v1-20261002';SOURCE=R/'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(SOURCE)=='37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'
s=importlib.util.spec_from_file_location('actual_frozen_trajectory_fixture',SOURCE);oracle=importlib.util.module_from_spec(s);s.loader.exec_module(oracle)
s=importlib.util.spec_from_file_location('fixture_isolation_bridge',P/'isolated_trajectory_bridge.py');mod=importlib.util.module_from_spec(s);s.loader.exec_module(mod)
matrix=json.loads((ROOT/'witness-matrix.json').read_text());acceptance=json.loads((ROOT/'acceptance.json').read_text());worker=P/'synthetic_frozen_trajectory_worker.py';cases=[];rejections=[]
with tempfile.TemporaryDirectory(prefix='fixture-real-oracle-',dir=P) as temp:
 root=Path(temp)
 def isolate(db,digest):
  case=root/str(len(list(root.iterdir())));case.mkdir();contract=case/'contract.json';contract.write_text(json.dumps({'fixture_only':True,'fixture_sha256':digest}));output=case/'output';output.mkdir()
  holder=SimpleNamespace(verify_database=oracle.verify_database)
  bridge=mod.IsolatedTrajectory(holder,database=db,database_sha=digest,contract_path=contract,contract_sha=sha(contract),manifest_sha='synthetic-fixture-manifest',worker_path=worker,worker_sha=sha(worker),output=output)
  with bridge.install():result=holder.verify_database(db,digest)
  assert holder.verify_database is oracle.verify_database and bridge.completed and bridge.calls==1
  return result
 for entry in matrix['cases']:
  info=entry['database'];db=ROOT/'unpack/case-databases'/info['path'];h=sha(db);assert h==info['sha256'] and db.stat().st_size==info['bytes']
  direct=oracle.verify_database(db,h);isolated=isolate(db,h)
  direct_elapsed=direct.pop('elapsed_seconds');isolated_elapsed=isolated.pop('elapsed_seconds')
  assert direct==isolated and sha(db)==h
  cases.append({'key':entry['key'],'database_sha256':h,'events':direct['events'],'labels':direct['labels'],'max_abs_error':direct['max_abs_error'],'complete_result_equal_excluding_wall_time':True,'direct_seconds':direct_elapsed,'isolated_seconds':isolated_elapsed})
 for entry in acceptance['malformed_controls_refused']:
  db=ROOT/'mutations'/(entry['control']+'.sqlite');h=sha(db);assert h==entry['database_sha256']
  try:oracle.verify_database(db,h)
  except (AssertionError,ValueError,KeyError):pass
  else:raise AssertionError('original accepted mutated fixture '+entry['control'])
  try:isolate(db,h)
  except RuntimeError:pass
  else:raise AssertionError('isolated accepted mutated fixture '+entry['control'])
  assert sha(db)==h;rejections.append(entry['control'])
assert len(cases)==3 and len(rejections)==5 and sha(SOURCE)=='37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'
out=P/'actual-frozen-trajectory-synthetic-equivalence.json'
report={'at':datetime.now().astimezone().isoformat(),'fixture_only':True,'original_trajectory_sha256':sha(SOURCE),'bridge_sha256':sha(P/'isolated_trajectory_bridge.py'),'synthetic_worker_sha256':sha(worker),'cases':cases,'mutations_rejected_by_original_and_isolated':rejections,'complete_scientific_result_equal_except_elapsed_seconds':True,'synthetic_fixtures_only':True,'production_compact_reader_not_exercised':True,'actual_0030_not_executed':True,'Linux_production_worker_not_executed':True,'full_teacher_accepted':False}
with out.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
print(json.dumps({'path':str(out),'sha256':sha(out),'fixture_cases':len(cases),'mutations_rejected':len(rejections),'events':sum(x['events'] for x in cases),'labels':sum(x['labels'] for x in cases),'real0030_executed':False}))
