"""Inspect an existing terminal unit6 before unchanged original collection.

Never submits a task or runs numerical checks. Network inspection is single-use;
an insufficient-capacity result is a hold, never permission to fill a filesystem.
"""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,sys
from urllib.parse import urlsplit
import collection_storage_admission as storage

P=Path(__file__).resolve().parent
U=P.parent/'V2V-unit6-held-original-complete-preparation-20261030'
BOOTSTRAP='43ea0c8f7c116420f98e7d146df0ea8d24ca72f7123de19e3b2930856911717e'
COLLECTOR_SHA='ebe49ee4fa53ab38e300fe1c619accb3767666e04694b3025e2fa4d377ca5b59'
B=Path('/Volumes/Data/test/recover-before-fuse')

def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()

def save(path,row):
 with path.open('x') as f:json.dump(row,f,indent=2,allow_nan=False)

def artifact_url(a):
 url=a['url'].replace('10.100.35.118:8081','10.100.34.118:8081')
 parsed=urlsplit(url)
 assert parsed.scheme=='http' and parsed.hostname=='10.100.34.118' and parsed.port==8081
 assert not parsed.username and not parsed.password
 return url

def snapshot(task):
 task.reload();assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==BOOTSTRAP
 return {k:dict(bytes=v.size,sha256=v.hash,url=v.url) for k,v in task.artifacts.items() if k!='host-transfer-fixed-gate'}

def require_tmpfs(path):
 path=Path(path).resolve();rows=[]
 for line in Path('/proc/self/mountinfo').read_text().splitlines():
  before,after=line.split(' - ',1);fields=before.split();mount=Path(fields[4])
  if path.is_relative_to(mount):rows.append((len(mount.parts),after.split()[0]))
 assert rows and max(rows)[1]=='tmpfs','Shared-memory route requires an actual tmpfs mount'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--storage-root',type=Path,required=True);ap.add_argument('--storage-kind',choices=['shared_memory','disk'],required=True);a=ap.parse_args()
 assert sys.platform=='linux' and not sys.flags.optimize
 assert a.storage_root.is_absolute() and a.storage_root.is_relative_to(B)
 assert not any(p.is_symlink() for p in (a.storage_root,*a.storage_root.parents))
 if a.storage_kind=='shared_memory':require_tmpfs(a.storage_root)
 sys.path.insert(0,str(U));from unit6_release_gate import authority
 authority()
 sub=U/'unit6-submission.json'
 if not sub.exists():print(json.dumps(dict(held_existing_unit6_submission_missing=True,production_or_numeric_started=False)));return
 submission=json.loads(sub.read_bytes());assert submission['unit_index']==6 and submission['source_sha256']==BOOTSTRAP
 from clearml import Task
 from clearml.backend_api.session import Session
 import requests
 task=Task.get_task(task_id=submission['task_id']);rows=snapshot(task)
 if str(task.status) not in ['completed','failed','stopped']:
  print(json.dumps(dict(task_id=task.id,status=str(task.status),held_original_task_not_terminal=True,capacity_network_attempt_started=False)));return
 if str(task.status)!='completed':
  print(json.dumps(dict(task_id=task.id,status=str(task.status),held_unsuccessful_production_preservation_still_required=True,capacity_network_attempt_started=False)));return
 assert {'complete-unit-archive','complete-unit-seal'}<=set(rows)
 resources=storage.current_resources(a.storage_root)
 lower=storage.capacity(dict(all_materialized_member_bytes=0),rows,storage_kind=a.storage_kind,**resources)
 if not lower['admitted']:
  print(json.dumps(dict(task_id=task.id,held_minimum_registered_download_capacity=True,admission=lower,capacity_network_attempt_started=False)));return
 claim=a.storage_root/'registered-capacity-inspection.once.json'
 save(claim,dict(at=datetime.datetime.now().astimezone().isoformat(),task_id=task.id,artifacts=rows,source_sha256=digest(__file__),automatic_retry=False,numeric_attempt_consumed=False))
 try:
  headers=Session().add_auth_headers({'Accept-Encoding':'identity'})
  sr=rows['complete-unit-seal'];assert 0<sr['bytes']<1024**2
  with requests.get(artifact_url(sr),headers=headers,stream=True,allow_redirects=False,timeout=(15,120)) as response:
   assert response.status_code==200;response.raw.decode_content=False
   raw=response.raw.read(sr['bytes']+1)
  assert len(raw)==sr['bytes'] and hashlib.sha256(raw).hexdigest()==sr['sha256']
  seal=json.loads(raw)
  original=B/'V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/collect_case_candidate.py';assert digest(original)==COLLECTOR_SHA
  spec=importlib.util.spec_from_file_location('unchanged_original_unit6_seal_validation',original);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
  units=original.parent.parent/'full81-original-execution-units-20261024/execution-units.json'
  assert digest(units)=='028f962f47ae98b02a432ddf76e8a3303d7ff53ef3823d03354e36b5301be87d'
  unit=json.loads(units.read_bytes())['units'][6];module.validate_seal(seal,unit)
  ar=rows['complete-unit-archive']
  with requests.get(artifact_url(ar),headers=headers,stream=True,allow_redirects=False,timeout=(15,120)) as response:
   assert response.status_code==200;response.raw.decode_content=False
   sizes=storage.archive_sizes(response.raw,archive_bytes=ar['bytes'],archive_sha256=ar['sha256'],seal=seal)
   assert response.raw.read(1)==b''
  assert snapshot(task)==rows and str(task.status)=='completed'
  admission=storage.capacity(sizes,rows,storage_kind=a.storage_kind,**storage.current_resources(a.storage_root))
  result=dict(at=datetime.datetime.now().astimezone().isoformat(),task_id=task.id,registered_artifacts=rows,original_frozen_seal_validation_passed=True,exact_full_archive_source_preinspection=sizes,capacity=admission,original_collector_source_SHA256=COLLECTOR_SHA,original_collector_not_executed=True,numeric_or_model_executed=False,source_payload_stored_or_deleted=False,automatic_retry=False,original_collection_per_member_SHA_still_required=True)
  save(a.storage_root/'registered-collection-capacity-result.json',result)
  print(json.dumps(result))
 except BaseException as e:
  save(a.storage_root/'registered-capacity-inspection-failure.json',dict(type=type(e).__name__,message=str(e),automatic_retry=False));raise

if __name__=='__main__':main()
