"""Separate Linux Task for full registered-byte and independent cohort collection.
Not submitted. Requires explicit one-shot collection scope and fresh A100 admission.
"""
from pathlib import Path
import sys,os,json,hashlib,base64,importlib.util,subprocess,datetime,shutil,platform
EMBEDDED = None  # Filled and fully SHA checked by the112 source assembler.
BASE=Path('/Volumes/Data/test/recover-before-fuse')
C=BASE/'forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026'
BOOTSTRAP='545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768'
JOB_SHA='da312c03a7bab0619d15e2fbe504399cd17bdd2e9000ed134ff4f97b6d599b4f'
HOST='http://10.100.34.118:8081'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def write_once(path,raw):
 assert not any(p.is_symlink() for p in (path,*path.parents))
 path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():assert path.is_file() and path.read_bytes()==raw
 else:
  with path.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
def stage_sources(local,include_original):
 observed=[]
 for name,row in EMBEDDED.items():
  assert name.startswith(('local/','original/')) and '..' not in Path(name).parts
  if name.startswith('original/') and not include_original:continue
  if name.startswith('local/') and include_original:continue
  raw=base64.b64decode(row['base64'],validate=True);assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256']
  target=(C.parent/name.removeprefix('original/')) if include_original else (local/name.removeprefix('local/'))
  write_once(target,raw);assert sha(target)==row['sha256'];observed.append(dict(role=name,bytes=len(raw),sha256=row['sha256']))
 return observed
def validate_collection_plan(p):
 assert p['approved'] is True and p['scope']=='mainforest2027_reference_alias_independent_terminal_collection_once'
 assert type(p['maximum_attempts']) is int and p['maximum_attempts']==1 and p['automatic_retry'] is False
 assert p['bootstrap_sha256']==BOOTSTRAP and p['job_sha256']==JOB_SHA
 assert type(p['source_task']) is str and len(p['source_task'])==32 and all(c in '0123456789abcdef' for c in p['source_task'])
 assert p['source_task']!='6291e52825e245a08c9a113fd80d1707'
 assert p['sequences']==46 and p['events']==7445 and p['factor_rows']==225177
 assert p['semantic_tolerance']==[1e-8,1e-8] and p['factor_tolerance']==[1e-4,1e-4]
 assert p['preserve_existing_tasks'] is True and p['source_deletion_allowed'] is False and p['Mac_computation_allowed'] is False
 return p['source_task']
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def main():
 assert platform.system()=='Linux' and not sys.flags.optimize
 from clearml import Task
 task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='mainforest2027 independent reference alias terminal collection once',reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,output_uri=HOST)
 p=json.loads(task.get_parameters()['General/collection']);source_id=validate_collection_plan(p);assert sha(__file__)==p['entry_sha256']
 source=Task.get_task(task_id=source_id);source.reload();assert str(source.status) in ('completed','failed','stopped')
 assert hashlib.sha256(source.data.script.diff.encode()).hexdigest()==BOOTSTRAP
 sub=p['source_submission'];assert sub['task_id']==source.id and sub['bootstrap_sha256']==BOOTSTRAP
 plan=json.loads(source.get_parameters()['General/plan']);assert sub['plan']==plan and plan['bootstrap_sha256']==BOOTSTRAP
 parent=Task.get_task(task_id='780b98fe452046249fdddcb33b3c7b7b');parent.reload()
 assert task.data.to_dict()['container']==source.data.to_dict()['container']==parent.data.to_dict()['container']
 # Stage only small embedded code on the large cache; no original namespace overwrite.
 cache=Path('/clearml_agent_cache');assert cache.is_dir() and cache.stat().st_dev!=Path('/').stat().st_dev
 local=cache/('rbf-independent-full46-'+task.id);local.mkdir(mode=0o700,exist_ok=False)
 report=dict(source_task=source.id,collection_task=task.id,started=datetime.datetime.now().astimezone().isoformat(),full46_accepted=False,automatic_retry=False,teacher_modified=False)
 try:
  report['local_sources']=stage_sources(local,False)
  route=load('collection_route',local/'bootstrap_reference_alias_dependency_first.py');assert sha(local/'bootstrap_reference_alias_dependency_first.py')==BOOTSTRAP
  workspace=route.storage_workspace(task)
  report['resources']=route.admit(task,plan,workspace)
  route.durable(local/'collection-resources.json',report['resources'])
  publisher=Task.get_task(task_id=sub['publication_task']);publisher.reload();assert str(publisher.status)=='completed'
  jobpub=Task.get_task(task_id=plan['job_publication_task']);jobpub.reload();assert str(jobpub.status)=='completed'
  jobtar=local/'paired-runtime-job-reference-alias-repair.tar.gz'
  route.fetch(jobpub.artifacts['paired-runtime-job'],jobtar,route.ASSETS['paired-runtime-job'])
  job=local/'job';extent=route.extract_regular(jobtar,job);assert extent['bytes']==plan['job_unpacked_bytes']==16978236
  checker=load('collection_full46',local/'verify_reference_alias_collected_full46.py');checker.validate_published_job(job,jobtar)
  # This package is immutable; the source module preflight is independent of data.
  report['module_preflight']=route.verify_cuda_module_closure(job,workspace)
  assert not BASE.exists(),'Fresh original namespace required; preserve any pre-existing namespace'
  manifest=json.loads((job/'full-original-namespace-union-manifest-20261024.json').read_bytes());expected={r['bundle_relative_path']:r for r in manifest['files']}
  assert len(expected)==32696 and manifest['total_bytes']==3188374977
  artifacts=dict(source.artifacts);identities={k:(a.size,a.hash,a.url) for k,a in artifacts.items()};total=sum(a.size for a in artifacts.values())
  selected_bytes=0
  # An early failed producer may never have entered the preserving pipeline.
  # Its existing small registered artifacts must still reach the original collector.
  if {'attempt-preservation','attempt-preservation-readback'}<=set(artifacts):
   index_asset=artifacts['attempt-preservation-readback'];index_path=workspace/'collection-archive-index.json'
   route.fetch(index_asset,index_path,dict(bytes=index_asset.size,sha256=index_asset.hash))
   index=json.loads(index_path.read_bytes());archive=artifacts['attempt-preservation']
   assert index['archive_bytes']==archive.size and index['archive_sha256']==archive.hash
   assert all(type(r['bytes']) is int and r['bytes']>=0 for r in index['members'])
   selected_bytes=sum(r['bytes'] for r in index['members'] if Path(r['name']).suffix in ('.json','.jsonl','.log'))
  required=total+route.ASSETS['full-original-namespace']['bytes']+selected_bytes+5*1024**3
  report['collection_storage_required_bytes']=required
  assert shutil.disk_usage(local).free>required,'Complete registered artifacts plus original namespace transport and margin required'
  tar=workspace/'collection-original-namespace.tar';route.fetch(publisher.artifacts['full-original-namespace'],tar,route.ASSETS['full-original-namespace'])
  assert route.extract_regular(tar,BASE,expected)==dict(files=32696,bytes=3188374977)
  sys.path.insert(0,str(job));os.environ['PYTHONDONTWRITEBYTECODE']='1'
  report['original_gates']=route.materialize_original_namespace(job,BASE)
  report['original_support_sources']=stage_sources(local,True)
  write_once(local/'authorized-full46-reference-alias-retry-20261102.json',(json.dumps(sub,indent=2)+'\n').encode())
  # Fresh process: no model/oracle module cache inherited from this setup process.
  run=subprocess.run([sys.executable,'-B',str(local/'collect_reference_alias_outputs.py')],cwd=local,env=os.environ.copy(),stdout=(local/'collector.stdout').open('xb'),stderr=(local/'collector.stderr').open('xb'))
  report['collector_exit']=run.returncode;assert run.returncode==0,'Independent collection failed; retain evidence; no retry'
  source.reload();assert {k:(a.size,a.hash,a.url) for k,a in source.artifacts.items()}==identities
  assert str(source.status) in ('completed','failed','stopped') and hashlib.sha256(source.data.script.diff.encode()).hexdigest()==BOOTSTRAP
  out=local/('terminal-readback-'+source.id);state=json.loads((out/'collection-state.json').read_bytes())
  report['collection_stage']=state['stage']
  report['full46_accepted']=state['stage']=='complete_supplied_train_scope_accepted'
  if report['full46_accepted']:
   accepted=json.loads((out/'accepted-supplied-train-scope.json').read_bytes())
   assert accepted['supplied_train_mainforest2027_independent_validation_accepted'] is True and accepted['sequences']==46 and accepted['events']==7445 and accepted['factor_rows']==225177
   assert accepted['full_goal_A_K_accepted'] is False
  report['finished']=datetime.datetime.now().astimezone().isoformat()
 except BaseException as exc:
  report['error_type']=type(exc).__name__;raise
 finally:
  route_path=local/'collection-result.json';write_once(route_path,(json.dumps(report,indent=2)+'\n').encode())
  out=local/('terminal-readback-'+source.id)
  outputs=[route_path,local/'collection-resources.json',local/'collector.stdout',local/'collector.stderr']+[out/n for n in ['collection-state.json','registered-artifact-readback.json','metadata-member-readback.json','accepted-supplied-train-scope.json']]
  for path in outputs:
   if path.is_file():assert task.upload_artifact('independent-'+path.name,artifact_object=str(path),wait_on_upload=True,retries=0,delete_after_upload=False)
if __name__=='__main__':main()
