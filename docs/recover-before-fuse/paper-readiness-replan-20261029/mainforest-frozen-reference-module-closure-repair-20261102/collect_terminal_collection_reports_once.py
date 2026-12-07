"""Mac transports small final reports; both source and saved-byte SHA run112."""
from pathlib import Path
import json,base64,subprocess,shlex
from clearml import Task
from clearml.backend_api.session import Session
H=Path(__file__).absolute().parent
REMOTE='/home/lbin/rbf-mainforest-reference-alias-collection-task-preparation-v2-20261102/read_collection_reports_remote.py'
READER_SHA='5d43313704db32c14a1c72d67898ce973b52c65948c05493bc62f6f90eda9432'
def main():
 record=H/'authorized-independent-terminal-collection-once-20261102.json'
 if not record.exists():print(json.dumps(dict(stage='awaiting_same_collection_attempt',Task_created=False)));return
 sub=json.loads(record.read_bytes());t=Task.get_task(task_id=sub['task_id']);t.reload()
 if str(t.status) not in ('completed','failed','stopped'):print(json.dumps(dict(task=t.id,status=str(t.status),terminal=False)));return
 plan=json.loads(t.get_parameters()['General/collection']);assert plan['source_task']==sub['source_task'] and plan['entry_sha256']==sub['entry_SHA256']
 code='from pathlib import Path;import hashlib;print(hashlib.sha256(Path('+repr(REMOTE)+').read_bytes()).hexdigest())'
 r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(code)],capture_output=True,text=True);assert r.returncode==0 and r.stdout.strip()==READER_SHA
 out=Path('/Volumes/Data/test/recover-before-fuse/mainforest2027-independent-collection-'+t.id);out.mkdir(exist_ok=False)
 payload=dict(task=t.id,source_task=plan['source_task'],plan=plan,status=str(t.status),script=base64.b64encode(t.data.script.diff.encode()).decode(),artifacts=[dict(name=n,url=a.url,bytes=a.size,sha256=a.hash) for n,a in t.artifacts.items()],headers=Session().add_auth_headers({'Accept-Encoding':'identity'}))
 r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True)
 (out/'transport-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,'Report readback failed; retain same attempt; no automatic retry'
 v=json.loads(r.stdout);assert v['proof']['reader_SHA256']==READER_SHA
 for row in v['files']:
  q=out/row['name'];assert q.name==row['name'];q.write_bytes(base64.b64decode(row['data'],validate=True));row['data']=base64.b64encode(q.read_bytes()).decode()
 verify="import json,sys,base64,hashlib;p=json.load(sys.stdin)\nfor r in p['files']:\n raw=base64.b64decode(r['data'],validate=True);assert len(raw)==r['bytes'] and hashlib.sha256(raw).hexdigest()==r['sha256']\nprint(json.dumps(dict(saved_collection_reports_SHA_verified=True,proof=p['proof'],files=[{k:r[k] for k in ('name','bytes','sha256')} for r in p['files']])))"
 r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(verify)],input=json.dumps(v),capture_output=True,text=True);assert r.returncode==0,'Saved report byte verification failed'
 (out/'saved-collection-reports-SHA-on112.json').write_text(r.stdout+'\n');print(r.stdout)
if __name__=='__main__':main()
