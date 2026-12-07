"""Publish remaining authorized immutable inputs; verify on CPU-only SSH112."""
import datetime,fcntl,hashlib,json,re,subprocess,sys
from pathlib import Path
from clearml import Task
from clearml.storage.helper import _HttpDriver
ROOT=Path(__file__).resolve().parent

def save(p,v):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n');q.replace(p)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def main():
 with (ROOT/'publication.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);journal=ROOT/'publication.json';state=json.loads(journal.read_bytes())
  assert list(state['jobs'])==['1337'] and state['jobs']['1337']['status']=='completed'
  proof=ROOT/'seed1337-ssh-registered-input-readback.json';assert json.loads(proof.read_bytes())['all_registered_bytes_and_members_verified']
  with (ROOT/'remaining-publication-intent.json').open('x') as f:json.dump(dict(started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),authority='Approved dependency input repair and SSH112 scheduling',local_duplicate_readback_interrupted_after_independent_SSH_success=True),f)
  _HttpDriver._file_server_hosts=list(dict.fromkeys(_HttpDriver.get_file_server_hosts()+['http://10.100.34.118:8081']))
  jobs=json.loads((ROOT/'local-candidate-packages.json').read_bytes())['jobs']
  for seed in [2027,3407]:
   job=next(j for j in jobs if j['seed']==seed);path=Path(job['candidate_path']);assert path.stat().st_size==job['candidate_bytes'] and sha(path)==job['candidate_sha256']
   name=f'V2V native frozen dependency repaired input seed{seed} '+job['candidate_sha256'][:16];project='Thesis/Recover-Before-Fuse/Inputs'
   assert not Task.get_tasks(project_name=project,task_name='^'+re.escape(name)+'$')
   item=dict(name=name,status='creation_intent');state['jobs'][str(seed)]=item;save(journal,state)
   t=Task.create(project_name=project,task_name=name,task_type=Task.TaskTypes.data_processing,detect_repository=False,packages=False,add_task_init_call=False)
   item.update(task_id=t.id,status='created');save(journal,state)
   t.output_uri='http://10.100.34.118:8081';t.set_parameters(dict(seed=seed,bundle_sha256=job['candidate_sha256'],original_sources_unchanged=True,added_frozen_dependencies='paper_protocol.py,paper_evaluation_policy.py',scientific_acceptance=False));t.mark_started(force=True)
   assert t.upload_artifact('input-bundle',artifact_object=path,wait_on_upload=True,retries=0)
   t.mark_completed(force=True);t.reload();assert str(t.status)=='completed'
   a=t.artifacts['input-bundle'];assert a.hash==job['candidate_sha256'] and a.size==job['candidate_bytes']
   item.update(status='completed',url=a.url,sha256=a.hash,bytes=a.size);save(journal,state)
   subprocess.run([sys.executable,str(ROOT/'ssh_input_readback.py'),str(seed)],check=True)
   admitted=json.loads((ROOT/'ssh-admitted-inputs.json').read_bytes())['jobs'][str(seed)];item.update(admitted);save(journal,state)
   print(json.dumps(dict(seed=seed,status='published_and_independently_read_back',task_id=t.id)),flush=True)
if __name__=='__main__':main()
