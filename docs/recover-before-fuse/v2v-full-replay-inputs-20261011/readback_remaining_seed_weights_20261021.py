"""Full registered weight archive byte readback and selected restoration; no model execution."""
import datetime,hashlib,importlib.util,json,os,tarfile
from pathlib import Path
import requests
from clearml import Task
from clearml.backend_api.session import Session
from urllib.parse import urlsplit
B=Path(__file__).resolve().parent
OUT=Path('/Volumes/Data/test/recover-before-fuse/remaining-seed-scorer-weight-readback-20261021')
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for x in iter(lambda:f.read(1024**2),b''):h.update(x)
 return h.hexdigest()
def main():
 OUT.mkdir(exist_ok=True)
 rows=[]
 for seed in (1337,3407):
  old=json.loads((B.parent/f'v2v-native-training-3090-dependency-candidate-20261011/seed{seed}-checkpoint-SSH112-readback.json').read_text())
  package=json.loads((B/f'A100-complete-scorer-storage-payload-seed{seed}-20261021.json').read_text())
  assert sha(package['plan'])==package['plan_sha256'];plan=json.loads(Path(package['plan']).read_text())
  registered=old['registered_artifacts']['identity-training'];expected=plan['weights_archive']
  assert registered['sha256']==expected['sha256'] and registered['bytes']==expected['bytes'] and expected['task']==old['task_id']
  task=Task.get_task(task_id=expected['task']);assert str(task.status)=='completed'
  art=task.artifacts['identity-training'];assert art.url==registered['url'] and art.hash==registered['sha256'] and art.size==registered['bytes']
  root=OUT/f'seed{seed}';root.mkdir(exist_ok=True);archive=root/'identity-training.tar.gz'
  if not archive.exists():
   part=archive.with_suffix(archive.suffix+'.partial');assert not part.exists()
   assert urlsplit(registered['url']).netloc=='10.100.34.118:8081'
   headers=Session().add_auth_headers({'Accept-Encoding':'identity'})
   with requests.get(registered['url'],headers=headers,stream=True,timeout=(15,120),allow_redirects=False) as response:
    response.raise_for_status();assert response.status_code==200 and response.headers.get('Content-Encoding','identity')=='identity';h=hashlib.sha256();count=0
    with part.open('xb') as f:
     for block in response.raw.stream(1024**2,decode_content=False):
      count+=len(block);assert count<=expected['bytes'];h.update(block);f.write(block)
     f.flush();os.fsync(f.fileno())
    assert count==expected['bytes'] and h.hexdigest()==expected['sha256']
   part.rename(archive)
  assert archive.stat().st_size==expected['bytes'] and sha(archive)==expected['sha256']
  candidate=B/f'full-scorer-seed{seed}-candidate-20261021/storage-optimized'
  spec=importlib.util.spec_from_file_location(f'bootstrap_{seed}',candidate/'bootstrap_complete_scorer.py');boot=importlib.util.module_from_spec(spec);spec.loader.exec_module(boot)
  pins=json.loads((candidate/'storage-entry-pins.json').read_text());assert sha(candidate/'bootstrap_complete_scorer.py')==pins['bootstrap_complete_scorer.py']
  ck=root/'checkpoint';ck.mkdir(exist_ok=True)
  source=Path(plan['payload_members']['checkpoint/checkpoint.json']['path']);assert sha(source)==plan['checkpoint_sha256']
  if not (ck/'checkpoint.json').exists():
   with (ck/'checkpoint.json').open('xb') as f:f.write(source.read_bytes())
  boot.selected_weights(archive,root,plan)
  assert sha(ck/'checkpoint.json')==plan['checkpoint_sha256'] and sha(ck/'weights.pt')==plan['weights_sha256']
  # No torch/unpickle/model forward: exact accepted checkpoint bytes only.
  result=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),seed=seed,source_task=expected['task'],source_status=str(task.status),
   archive=dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive)),checkpoint_sha256=sha(ck/'checkpoint.json'),weights_sha256=sha(ck/'weights.pt'),
   weights_bytes=(ck/'weights.pt').stat().st_size,selected_restoration_uses_current_candidate=True,bootstrap_sha256=sha(candidate/'bootstrap_complete_scorer.py'),
   plan_sha256=package['plan_sha256'],all_registered_archive_bytes_verified=True,checkpoint_weights_restored=True,
   prior_numeric_qualification_reused=True,new_numeric_forward_executed=False,remote_tasks_modified=False,resource_admitted=False,scientific_acceptance=False)
  receipt=candidate/'full-weight-restoration-readback.json';assert not receipt.exists();receipt.write_text(json.dumps(result,indent=2)+'\n')
  rows.append(dict(seed=seed,receipt=str(receipt),sha256=sha(receipt)));print(json.dumps(result),flush=True)
 report=B/'remaining-seed-scorer-full-weight-readback-20261021.json';assert not report.exists()
 report.write_text(json.dumps(dict(seeds=rows,remote_tasks_modified=False,new_scientific_acceptance=False),indent=2)+'\n')
if __name__=='__main__':main()
