"""Bounded read-only collection for the one authorized full46 attempt.
Never create, enqueue, stop, restart or retry a task. Preserve incomplete downloads.
"""
from pathlib import Path
from clearml import Task
from clearml.backend_api.session import Session
import datetime,json,hashlib,requests,os,re,shutil
C=Path('/Volumes/Data/test/recover-before-fuse/forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026');I=C.parent;H=Path(__file__).absolute().parent;HOST='http://10.100.34.118:8081/'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as stream:
  for block in iter(lambda:stream.read(4*1024**2),b''):h.update(block)
 return h.hexdigest()
def save(p,value):
 tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def download(artifact,path):
 if path.exists():assert path.stat().st_size==artifact.size and sha(path)==artifact.hash;return
 part=path.with_name(path.name+'.part');assert not part.exists(),'Incomplete readback retained: inspect before any transfer retry'
 assert artifact.url.startswith(HOST)
 h=hashlib.sha256();n=0
 with requests.get(artifact.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(15,120)) as response:
  assert response.status_code==200;response.raw.decode_content=False
  with part.open('xb') as stream:
   for block in iter(lambda:response.raw.read(4*1024**2),b''):
    n+=len(block);assert n<=artifact.size;h.update(block);stream.write(block)
 assert n==artifact.size and h.hexdigest()==artifact.hash;os.replace(part,path)
def main():
 import sys,platform
 assert platform.system()=='Linux','Collector SHA/archive/acceptance work must not run on Mac'
 for name,pin in {'verify_registered_attempt_archive.py': 'e95fb32715801ecc0acea749b40abc461cc7e53d23491ff009d8033a8539e7fd', 'verify_collected_full46_scope.py': 'e62d6aa0e6ebba16cd2473678518e3c4ab0382535b886af83f5d2e0feeb85aaf'}.items():assert sha(I/name)==pin
 sys.path.insert(0,str(I));sys.path.insert(0,str(C));sys.path.insert(0,str(H))
 assert sha(H/'verify_reference_alias_collected_full46.py')=='5cd0b54b8e834ef31a6b5da88cb35b1ada8ba5bf17b8d6c9f34c8236747f0234'
 subpath=H/'authorized-full46-reference-alias-retry-20261102.json'
 if not subpath.exists():
  print(json.dumps(dict(stage='awaiting_explicit_split_storage_retry_authorization_and_submission',GPU_task_created=False)));return
 sub=json.loads(subpath.read_bytes());assert sub.get('task_id'),'Recorded creation without returned ID: inspect; do not duplicate'
 task=Task.get_task(task_id=sub['task_id']);task.reload();assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==sub['bootstrap_sha256']
 assert json.loads(task.get_parameters()['General/plan'])==sub['plan']
 if str(task.status) not in ('completed','failed','stopped'):
  print(json.dumps(dict(task_id=task.id,status=str(task.status),worker=getattr(task.data,'last_worker',None),terminal=False,registered_artifacts=list(task.artifacts),numerical_acceptance=False)));return
 out=H/('terminal-readback-'+task.id);out.mkdir(exist_ok=True);receipt=out/'registered-artifact-readback.json';state=out/'collection-state.json'
 if (out/'accepted-supplied-train-scope.json').exists():
  saved=json.loads(state.read_bytes());assert saved['task_id']==task.id and saved['stage']=='complete_supplied_train_scope_accepted'
  assert saved['receipt_sha256']==sha(out/'accepted-supplied-train-scope.json')
  old=json.loads(receipt.read_bytes());assert old['task_id']==task.id and old['bootstrap_sha256']==sub['bootstrap_sha256']
  assert {r['name']:(r['bytes'],r['sha256']) for r in old['artifacts']}=={name:(a.size,a.hash) for name,a in task.artifacts.items()}
  print(json.dumps(dict(task_id=task.id,already_collected_acceptance=str(out/'accepted-supplied-train-scope.json'),receipt_sha256=saved['receipt_sha256'],current_registered_artifact_identity_unchanged=True,full_goal_A_K_accepted=False)));return
 rows=[];expected=sum(a.size for a in task.artifacts.values());assert shutil.disk_usage(out).free>expected+5*1024**3
 save(state,dict(task=task.id,stage='registered_artifact_readback',status=str(task.status),bootstrap_sha256=sub['bootstrap_sha256'],automatic_retry=False,teacher_modified=False))
 for name,artifact in task.artifacts.items():
  assert re.fullmatch(r'[A-Za-z0-9_.-]+',name) and '..' not in name
  suffix='.tar' if name=='attempt-preservation' else ('.json' if name in ('storage-routing','bootstrap-result','resources','namespace-readback','execution-request','attempt-preservation-readback','attempt-preservation-error','cuda-module-preflight','original-gates-materialization') else '.bin')
  path=out/(name+suffix);download(artifact,path);rows.append(dict(name=name,path=str(path),bytes=artifact.size,sha256=artifact.hash,full_registered_byte_SHA_readback_passed=True))
 save(receipt,dict(task_id=task.id,producer_status=str(task.status),bootstrap_sha256=sub['bootstrap_sha256'],artifacts=rows,all_registered_artifacts_SHA_verified=True,teacher_modified=False))
 byname={r['name']:r for r in rows};meta=None;archive_index=None
 if {'attempt-preservation','attempt-preservation-readback'}<=set(byname):
  from verify_registered_attempt_archive import verify_archive
  archive_index=json.loads(Path(byname['attempt-preservation-readback']['path']).read_bytes());meta=out/'metadata';member_proof=out/'metadata-member-readback.json'
  if meta.exists():
   previous=json.loads(member_proof.read_bytes());assert previous['registered_archive_sha256']==byname['attempt-preservation']['sha256'] and previous['all_member_SHA_independently_readback_passed'] is True
  else:verify_archive(byname['attempt-preservation']['path'],archive_index,meta,registered_sha256=byname['attempt-preservation']['sha256'],registered_bytes=byname['attempt-preservation']['bytes'],progress=lambda r:print(json.dumps(r),flush=True))
 result=json.loads(Path(byname['bootstrap-result']['path']).read_bytes()) if 'bootstrap-result' in byname else {}
 if result.get('full46_numeric_receipt_coverage_complete') is not True or result.get('pipeline_exit_code')!=0:
  save(state,dict(task_id=task.id,stage='failed_or_incomplete_attempt_preserved',producer_status=str(task.status),registered_readback_sha256=sha(receipt),bootstrap_report=result,all_registered_artifacts_SHA_verified=True,attempt_archive_members_SHA_verified=meta is not None,accepted=False,automatic_retry=False,teacher_modified=False));print(json.dumps(dict(task_id=task.id,status=str(task.status),failure_preserved=str(out),accepted=False,automatic_retry=False)));return
 required={'storage-routing','execution-request','bootstrap-result','resources','namespace-readback','attempt-preservation','attempt-preservation-readback','cuda-module-preflight'};assert required<=set(byname) and meta is not None
 assert json.loads(Path(byname['cuda-module-preflight']['path']).read_bytes())==result['module_import_preflight']
 routing=json.loads(Path(byname['storage-routing']['path']).read_bytes())
 expected_workspace='/clearml_agent_cache/rbf-full46-'+task.id
 assert routing['workspace']==expected_workspace and routing['temporary_directory']==expected_workspace+'/tmp'
 assert routing['original_namespace']=='/Volumes/Data/test/recover-before-fuse'
 assert routing['root_required_free_bytes']==474870010671 and routing['root_free_bytes']>=474870010671
 assert routing['workspace_required_free_bytes']==112335929331 and routing['workspace_free_bytes']>=112335929331
 assert routing['teacher_reserve_unchanged'] is True and routing['namespace_relocated'] is False and routing['cleanup_performed'] is False
 import importlib.util
 routing_source=H/'bootstrap_reference_alias_dependency_first.py';assert sha(routing_source)=='545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768'==sub['bootstrap_sha256']
 spec=importlib.util.spec_from_file_location('a100_routing_candidate',routing_source);route=importlib.util.module_from_spec(spec);spec.loader.exec_module(route)
 route.validate_claim_resources(sub['plan'],task.data.last_worker,json.loads(Path(byname['resources']['path']).read_bytes()))
 parent=Task.get_task(task_id='780b98fe452046249fdddcb33b3c7b7b');parent.reload();assert task.data.to_dict()['container']==parent.data.to_dict()['container']
 publisher=Task.get_task(task_id=sub['publication_task']);publisher.reload();assert str(publisher.status)=='completed'
 pub=json.loads((I/'authorized-two-package-publication.json').read_bytes());assert pub['task_id']==publisher.id and pub['all_two_packages_full_SHA_readback_passed'] is True
 for r in pub['files']:assert publisher.artifacts[r['name']].hash==r['sha256'] and publisher.artifacts[r['name']].size==r['bytes'] and r['full_byte_SHA_readback_passed'] is True
 jobpub=Task.get_task(task_id=sub['plan']['job_publication_task']);jobpub.reload();assert str(jobpub.status)=='completed'
 assert jobpub.artifacts['paired-runtime-job'].hash=='da312c03a7bab0619d15e2fbe504399cd17bdd2e9000ed134ff4f97b6d599b4f' and jobpub.artifacts['paired-runtime-job'].size==1791462
 producer=Task.get_task(task_id='bb9fb313fca94978973795cb3fd327e0');producer.reload();assert str(producer.status)=='completed';artifacts={}
 for rank in range(8):
  name='replay-rank'+str(rank);a=producer.artifacts[name];artifacts[name]=dict(bytes=a.size,sha256=a.hash)
 from verify_reference_alias_collected_full46 import verify_collected
 request_row=byname['execution-request'];request=json.loads(Path(request_row['path']).read_bytes());job=H/'job'
 accepted=verify_collected(task_id=task.id,job=job,job_archive=H/'paired-runtime-job-reference-alias-repair.tar.gz',metadata=meta,index=archive_index,request=request,request_sha256=request_row['sha256'],bootstrap=result,resources=json.loads(Path(byname['resources']['path']).read_bytes()),namespace=json.loads(Path(byname['namespace-readback']['path']).read_bytes()),producer_artifacts=artifacts)
 accepted.update(at=datetime.datetime.now().astimezone().isoformat(),task_id=task.id,producer_status=str(task.status),registered_artifact_receipt_sha256=sha(receipt),all_member_readback_receipt_sha256=sha(out/'metadata-member-readback.json'),execution_request_sha256=request_row['sha256'],bootstrap_source_sha256=sub['bootstrap_sha256'])
 save(out/'accepted-supplied-train-scope.json',accepted);save(state,dict(task_id=task.id,stage='complete_supplied_train_scope_accepted',receipt=str(out/'accepted-supplied-train-scope.json'),receipt_sha256=sha(out/'accepted-supplied-train-scope.json'),full_goal_A_K_accepted=False,teacher_modified=False));print(json.dumps(dict(task_id=task.id,complete_supplied_train_scope_accepted=True,sequences=46,events=7445,factor_rows=225177,full_goal_A_K_accepted=False,collected=str(out))))
if __name__=='__main__':main()
