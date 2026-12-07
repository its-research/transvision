"""Exercise production worker logic on a synthetic fixture on Mac.

Only test-copy substitutions adapt the OS, job/runtime paths and six-event
fixture length. No production source or 0030 input is modified or executed.
"""
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import hashlib,importlib.util,json,shutil,tempfile
P=Path(__file__).resolve().parent;OLD=P.parent/'first0030-complete-numeric-preparation';R=Path('/Volumes/Data/test/recover-before-fuse');ROOT=R/'artifacts/rbf-exclusive-teacher-initial-trajectory-Linux-CPU-controls-v1-20261002';SOURCE=R/'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py';COMPACTOR=R/'local-workspace/transvision/tools/event_track_v2x/compact_teacher_database.py'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
s=importlib.util.spec_from_file_location('worker_test_compactor',COMPACTOR);compactor=importlib.util.module_from_spec(s);s.loader.exec_module(compactor)
s=importlib.util.spec_from_file_location('worker_test_original_trajectory',SOURCE);oracle=importlib.util.module_from_spec(s);s.loader.exec_module(oracle)
s=importlib.util.spec_from_file_location('worker_test_bridge',P/'isolated_trajectory_bridge.py');bridge=importlib.util.module_from_spec(s);s.loader.exec_module(bridge)
manifest=json.loads((OLD/'source-stage-manifest.json').read_text());runtime_specs=[x for x in manifest['files'] if x['name'].startswith('runtime/')];assert len(runtime_specs)==3
matrix=json.loads((ROOT/'witness-matrix.json').read_text());entry=next(x for x in matrix['cases'] if x['key']=='initial-merge-archived');good=ROOT/'unpack/case-databases'/entry['database']['path'];good_sha=entry['database']['sha256'];assert sha(good)==good_sha
acceptance=json.loads((ROOT/'acceptance.json').read_text());bad_spec=next(x for x in acceptance['malformed_controls_refused'] if x['control']=='missing_candidate');bad=ROOT/'mutations/missing_candidate.sqlite';assert sha(bad)==bad_spec['database_sha256']
checks=[]
with tempfile.TemporaryDirectory(prefix='fixture-production-worker-',dir=P) as tmp:
 root=Path(tmp)
 def run_case(source,digest):
  case=root/str(len(list(root.iterdir())));case.mkdir();job=case/'job';job.mkdir();runtime=case/'runtime';runtime.mkdir();out=case/'out';out.mkdir()
  for x in runtime_specs:
   target=runtime/Path(x['name']).name;shutil.copyfile(x['source'],target);assert sha(target)==x['sha256']
  shutil.copyfile(OLD/'sources.json',job/'sources.json');source_sha=sha(job/'sources.json')
  compact=case/'fixture.sqlite';storage=compactor.compact(source,compact,digest,max_output_bytes=64*1024**2);db_sha=storage['output_sha256']
  sealed=job/'sealed.json';sealed.write_text(json.dumps({'decoded_sha256':db_sha}));
  original=(P/'trajectory_worker.py').read_text();worker=original
  transforms=[("sys.platform != 'linux'","sys.platform not in ('linux', 'darwin')"),("contract['expected_events'] != 148","contract['expected_events'] != 6"),("Path('/job')",f"Path({str(job)!r})"),("Path('/runtime')",f"Path({str(runtime)!r})"),("sys.path.insert(0, '/runtime')",f"sys.path.insert(0, {str(runtime)!r})")]
  counts=[]
  for a,b in transforms:
   n=worker.count(a);assert n>=1,(a,n);worker=worker.replace(a,b);counts.append(n)
  worker_path=job/'test_only_trajectory_worker.py';worker_path.write_text(worker);compile(worker,str(worker_path),'exec')
  c=json.loads((P/'candidate-contract.json').read_text());c['expected_events']=6;c['metadata']['sources']={'name':'sources.json','sha256':source_sha};c['metadata']['sealed']={'name':'sealed.json','sha256':sha(sealed)};c['trajectory_isolation']['worker_sha256']=sha(worker_path)
  contract=job/'contract.json';contract.write_text(json.dumps(c));
  holder=SimpleNamespace(verify_database=oracle.verify_database)
  b=bridge.IsolatedTrajectory(holder,database=compact,database_sha=db_sha,contract_path=contract,contract_sha=sha(contract),manifest_sha=source_sha,worker_path=worker_path,worker_sha=sha(worker_path),output=out)
  try:
   with b.install():result=holder.verify_database(compact,db_sha)
   return {'result':result,'compact_sha256':db_sha,'transforms':counts,'child_completed':b.completed,'stderr_sha256':sha(out/'trajectory-child-stderr.log')}
  except RuntimeError:
   return {'failed_as_expected':True,'transforms':counts,'child_completed':b.completed,'stderr_sha256':sha(out/'trajectory-child-stderr.log')}
 direct=oracle.verify_database(good,good_sha);isolated=run_case(good,good_sha);assert isolated['child_completed'] and 'result' in isolated
 x=isolated['result'];direct.pop('elapsed_seconds');x.pop('elapsed_seconds');assert direct.pop('database_sha256')==good_sha and x.pop('database_sha256')==isolated['compact_sha256'];assert x==direct
 checks.append({'name':'production_worker_logic_matches_frozen_synthetic_trajectory','events':direct['events'],'labels':direct['labels'],'all_semantic_fields_equal':True,'test_only_substitution_counts':isolated['transforms']})
 try:oracle.verify_database(bad,bad_spec['database_sha256'])
 except (AssertionError,ValueError,KeyError):pass
 else:raise AssertionError('frozen oracle accepted malformed fixture')
 rejected=run_case(bad,bad_spec['database_sha256']);assert rejected['failed_as_expected'] and not rejected['child_completed']
 checks.append({'name':'production_worker_logic_rejects_missing_candidate','test_only_substitution_counts':rejected['transforms']})
assert sha(good)==good_sha and sha(bad)==bad_spec['database_sha256']
out=P/'production-worker-synthetic-environment-controls.json';report={'at':datetime.now().astimezone().isoformat(),'checks':checks,'all_checks_passed':True,'original_worker_sha256':sha(P/'trajectory_worker.py'),'bridge_sha256':sha(P/'isolated_trajectory_bridge.py'),'test_only_substitutions':['allow Mac OS','fixture event count 6 instead of 148','synthetic job path','synthetic runtime path','synthetic runtime import path'],'actual_linux_production_entry_not_executed':True,'actual_0030_not_executed':True,'scientific_acceptance':False}
with out.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
print(json.dumps({'path':str(out),'sha256':sha(out),'checks':len(checks),'synthetic_only':True,'linux_not_executed':True}))
