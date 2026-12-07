"""Current API metadata transport; all log analysis and SHA work on112."""
from pathlib import Path
from clearml import Task
import json,base64,subprocess,shlex
D=Path(__file__).absolute().parent;P=D.parent
remote=r'''
import sys,json,base64,hashlib,pathlib,datetime,subprocess
p=json.load(sys.stdin);now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
out={'at':now.isoformat(),'full_A_K_complete':False,'Mac_computation':False,'tasks':p['tasks']}
teacher=p['tasks']['teacher3407'];latest={};cpu={}
for block in teacher.pop('logs'):
 for line in block.splitlines():
  try:r=json.loads(line)
  except ValueError:continue
  if not isinstance(r,dict):continue
  sid=r.get('sequence')
  if not sid:continue
  if r.get('phase')=='sequence_internal_progress' and isinstance(r.get('child_record'),dict):
   pr=r['child_record'].get('progress')
   if isinstance(pr,dict) and 'label_counts' in pr:latest[sid]=dict(observed_epoch=r.get('observed_epoch'),progress=pr)
  if r.get('phase')=='sequence_CPU_sample':cpu[sid]=r
teacher['latest_internal_progress_by_sequence']=latest;teacher['latest_CPU_sample_by_sequence']=cpu
start=datetime.datetime.fromisoformat(teacher['started'])
teacher['platform_elapsed_wall_seconds_includes_initialization']=(now-start).total_seconds()
teacher['full_six_scope_sequences']=1;teacher['complete_original_five_scope_sequences']=46
teacher['whole_remaining45_terminal_collection_and_full46_join_required']=True
for n,t in p['tasks'].items():
 if n=='teacher3407':continue
 if t.get('started') and t['started']!='None':
  start=datetime.datetime.fromisoformat(t['started']);end=datetime.datetime.fromisoformat(t['completed']) if t.get('completed') and t['completed']!='None' else now
  t['platform_elapsed_wall_seconds_includes_initialization']=(end-start).total_seconds()
storage=p['tasks']['storage_probe']
storage['failure_exact_exception']='KeyError: authorization_json'
storage['capacity_not_observed']=True;storage['automatic_retry']=False
diag=pathlib.Path('/home/lbin/rbf-approved-controller-mount-dispatch-20261101/namespace/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/cgroup-controller-routing-candidate-20261030/approved-collector-readback/original-metadata-artifact.json')
raw=diag.read_bytes();assert hashlib.sha256(raw).hexdigest()=='af099261f37954feabc6a8f6374c3589b9e39e11fcea0780347feb6fb1bf626b';d=json.loads(raw)
out['teacher_CPU_diagnostic']={'at':d['at'],'processes':[dict(sequence=r['sequence'],PID=r['PID'],wall_sample_seconds=r['after']['at']-r['before']['at'],CPU_delta_seconds=r['CPU_delta_seconds'],same_process_identity=r['same_process_identity'],quota_chain_proven=r['cgroup']['quota_chain_proven'],effective_quota_cores=r['cgroup']['effective_quota_cores']) for r in d['processes']],'summed_CPU_delta_seconds':sum(r['CPU_delta_seconds'] for r in d['processes']),'CPU_growth_alone_does_not_prove_useful_work':True,'no_resource_change':True}
cid='fd566213db313da4780a3ae5813778d7a744e55bece66f7b042bfcfa32531119'
x=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
logs=subprocess.check_output(['docker','logs','--tail','12',cid],stderr=subprocess.STDOUT).decode()
start=datetime.datetime.fromisoformat(x['State']['StartedAt'].replace('Z','+00:00'));end=now if x['State']['Running'] else datetime.datetime.fromisoformat(x['State']['FinishedAt'].replace('Z','+00:00'))
out['teacher1337_0025']=dict(CID=cid,state=x['State'],restart_count=x['RestartCount'],actual_wall_seconds=(end-start).total_seconds(),last_production_log=logs,full_sequence_qualified=False)
raw=base64.b64decode(p['prior_index'],validate=True);assert hashlib.sha256(raw).hexdigest()=='cc8a0396d4fc2bea9fadfb86f886bef154748d084869cdc633a14f3ed6239ea6';old=json.loads(raw)
proofraw=base64.b64decode(p['new_proof'],validate=True);proof=json.loads(proofraw)
assert proof['original_per_report_assertions_preserved']==30 and proof['original_loop_AST_identical_in_this_interpreter'] is True
assert proof['checked_subset']['sequences']==['0029'] and '0029' not in old['source_checked_sequences']
r=proof['records'][0]
index=dict(kind='teacher3407_thirteen_original30_report_source_checks_partial_index',at=now.isoformat(),source_checked_sequences=sorted(old['source_checked_sequences']+['0029']),source_checked_report_count=13,reported_counts={k:old['reported_counts'][k]+r[v] for k,v in [('events','events'),('labels','labels'),('factor_rows','factors')]},prior_twelve_index_SHA256=hashlib.sha256(raw).hexdigest(),new0029_source_proof_SHA256=hashlib.sha256(proofraw).hexdigest(),source_checked_target_reports_not_complete_sequence_or_cohort_acceptance=True,whole45_terminal_and_full46_source_join_still_required=True,complete_six_scope_teacher_sequences=1,full_teacher_qualified=False,priority_training_admitted=False,full_A_K_complete=False)
out['teacher3407_partial_index']=index
files=[]
for name,value in [('current-execution-evidence.json',out),('thirteen-partial-source-checked-target-index.json',index)]:
 b=(json.dumps(value,indent=2)+'\n').encode();files.append(dict(name=name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode()))
print(json.dumps(dict(files=files)))
'''
tasks={}
for name,tid in [('teacher3407','18abed2123c14d63ac411ec7ea6ba611'),('storage_probe','c560d79d505341b5b969b04c621b4086'),('SparseCoop_GC24','8dd3bf0dcf064ac8b9e77606f80fd542')]:
 t=Task.get_task(task_id=tid);t.reload()
 tasks[name]=dict(task_id=tid,status=str(t.status),started=str(t.data.started),completed=str(t.data.completed),last_worker=t.data.last_worker,artifacts={n:dict(url=a.url,bytes=a.size,sha256=a.hash) for n,a in t.artifacts.items()})
 if name=='teacher3407':tasks[name]['logs']=t.get_reported_console_output(number_of_reports=40)
outdir=D/'reconciled-current-evidence';assert not outdir.exists();outdir.mkdir()
payload=dict(tasks=tasks,prior_index=base64.b64encode((P/'teacher3407-metadata-only-refresh-20261031T192040/twelve-partial-source-checked-target-index-20261101.json').read_bytes()).decode(),new_proof=base64.b64encode((D/'teacher0029-readback/unchanged-original30-partial-source-check.json').read_bytes()).decode())
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(payload),capture_output=True,text=True,timeout=45);assert r.returncode==0,r.stderr
d=json.loads(r.stdout)
for row in d['files']:
 with (outdir/row['name']).open('xb') as f:f.write(base64.b64decode(row['data'],validate=True))
 row['data']=base64.b64encode((outdir/row['name']).read_bytes()).decode()
verify="import json,sys,base64,hashlib;p=json.load(sys.stdin);\nfor r in p['files']:\n b=base64.b64decode(r['data'],validate=True);assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']\nprint(json.dumps(dict(all_saved_files_SHA_verified_on112=True,files=[{k:r[k] for k in ['name','bytes','sha256']} for r in p['files']])))"
v=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(verify)],input=json.dumps(d),capture_output=True,text=True,timeout=30);assert v.returncode==0,v.stderr
with (outdir/'complete-SHA-readback.json').open('x') as f:f.write(v.stdout+'\n')
print(v.stdout)
