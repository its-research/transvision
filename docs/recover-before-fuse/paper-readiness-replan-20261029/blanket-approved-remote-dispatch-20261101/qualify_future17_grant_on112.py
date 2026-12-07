"""Original source-only grant and inventory admission. No archive HTTP GET."""
from pathlib import Path
import json,base64,subprocess,shlex,datetime
from clearml import Task
D=Path(__file__).absolute().parent;P=D.parent;R=P.parent/'teacher1337-bounded-sequence-stage-20261027'
remote=r'''
import sys,json,base64,hashlib,pathlib,tempfile,importlib.util,datetime,subprocess
p=json.load(sys.stdin)
raw=base64.b64decode(p['worker'],validate=True)
assert hashlib.sha256(raw).hexdigest()=='902c16dfba39c16e3e056847bbc9fdbf245a81a808808b817693d5ea350677d5'
grant=p['grant_text'];digest=hashlib.sha256(grant.encode()).hexdigest();g=json.loads(grant)
with tempfile.TemporaryDirectory(prefix='rbf-future17-grant-source-preflight-') as t:
 f=pathlib.Path(t)/'worker.py';f.write_bytes(raw);spec=importlib.util.spec_from_file_location('original_canonical_worker',f);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 rows=[]
 for job in p['jobs']:
  job.update(authorization_text=grant,authorization_SHA256=digest,all_rows=g['rows'],sources=p['sources'],headers_in_memory={'Authorization':'control-no-HTTP-request'})
  m.validate_job(job);m.load_pinned_sources(job)
  rows.append(dict(rank=job['row']['rank'],sequences=job['row']['sequences'],original_worker_job_gate_passed=True,original_frozen_inventory_and_selected_member_binding_passed=True))
active=subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines()
result=dict(at=datetime.datetime.now().astimezone().isoformat(),authorization_SHA256=digest,rows=rows,actual_archive_GET_executed=False,source_attempts_consumed=0,resource_gate_current_active_containers=active,launch_held_until_original_idle_and_fresh_registration_and_resource_checks=True,numeric_or_model_executed=False,payload_stored=False,Mac_computation=False)
b=(json.dumps(result,indent=2)+'\n').encode();print(json.dumps(dict(data=base64.b64encode(b).decode(),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())))
'''
grant_text=(D/'future17-source-per-rank-explicit-authorization.json').read_text();g=json.loads(grant_text)
task=Task.get_task(task_id=g['source_task']);task.reload();assert str(task.status)=='completed'
jobs=[]
for row in g['rows']:
 a=task.artifacts[row['registered_artifact']['artifact']]
 before=dict(source_task=task.id,status=str(task.status),artifact=row['registered_artifact']['artifact'],bytes=a.size,sha256=a.hash,url=a.url,observed_at=datetime.datetime.now().astimezone().isoformat())
 jobs.append(dict(source_task=task.id,row=row,root='/home/lbin/rbf-teacher1337-canonical-source-verify-only-rank%d-first-20261101'%row['rank'],inventory_text=Path(row['inventory_path']).read_text(),registration_before=before,url=a.url))
sources={n:(R/(n+'.py')).read_text() for n in ['original_source_member_wire','stream_original_archive_selected_sequence_wire','original_source_batch_member_wire','stream_original_archive_selected_batch_wire']};sources['canonical_source_verify_only_wire']=(P/'canonical_source_verify_only_wire.py').read_text()
payload=dict(worker=base64.b64encode((P/'canonical_source_verify_only_worker_candidate.py').read_bytes()).decode(),grant_text=grant_text,jobs=jobs,sources=sources)
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(payload),capture_output=True,text=True,timeout=45)
with (D/'future17-grant-preflight-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,actual_archive_GET=False),f,indent=2)
assert r.returncode==0,r.stderr
d=json.loads(r.stdout)
with (D/'future17-grant-and-original-inventory-preflight-on112.json').open('xb') as f:f.write(base64.b64decode(d['data'],validate=True))
print(json.dumps({k:v for k,v in d.items() if k!='data'}))
