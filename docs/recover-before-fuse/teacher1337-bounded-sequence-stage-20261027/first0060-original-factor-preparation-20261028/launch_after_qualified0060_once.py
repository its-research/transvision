"""First factor-only0060 attempt, gated on the real completed target pipeline."""
from pathlib import Path
import argparse,datetime,hashlib,json,shlex,subprocess
HERE=Path(__file__).resolve().parent
T=HERE.parent
B=Path('/Volumes/Data/test/recover-before-fuse')
COMPLETE=B/'teacher1337-existing-three-numerics-completion-20261028T0405'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def target_admitted():
 marker=T/'existing-three-rank6-whole-tool-exit0.json'
 audit=COMPLETE/'0060-complete-source-and-original-postconditions.json'
 if not marker.exists() or not audit.exists():return None
 observed=json.loads(marker.read_bytes());assert observed['actual_tool_session']==90641 and observed['actual_whole_tool_exit_code']==0
 final=json.loads((COMPLETE/'pipeline-terminal.json').read_bytes());assert final['any_stage_needs_review'] is False
 row=final['results']['0060'];assert row['collector_actual_exit_code']==row['numeric_actual_exit_code']==row['postcheck_actual_exit_code']==0
 assert row['complete_scoped_six_oracle_and_source_passed'] and row['postcheck_SHA']==sha(audit)
 proof=json.loads(audit.read_bytes());assert proof['sequence']=='0060' and proof['events']==203 and proof['observations']==9835
 assert proof['actual_container_exit_code']==0 and proof['complete_scoped_six_oracle_source_postcheck_passed']
 assert proof['source_proof']['all_original_seven_member_SHA_reread'] and proof['all_collected_file_SHA_passed']
 report=Path(proof['result_file']);assert sha(report)==proof['result_file_SHA']
 assert proof['original_database_SHA']=='18e8902ab73455f7209e7db8dba76535640eafa6af9553a93a1c96bea4f20454'
 return dict(path=str(audit),sha256=sha(audit),report=str(report),report_sha256=sha(report))

REMOTE=r'''
from pathlib import Path
import sys,json,hashlib,subprocess,shutil,time,os
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-original1337-first0060-factors-20261028');assert not root.exists()
old=Path('/home/lbin/rbf-teacher1337-sequence0060-original-prepared-20261028T0025')
state=json.loads(subprocess.check_output(['docker','inspect','rbf-teacher1337-seq0060-original-numeric-20261028'],text=True))[0]['State']
assert state['Status']=='exited' and state['ExitCode']==0 and not state['Running']
assert json.loads((old/'numeric-supervisor-terminal.json').read_bytes())['observed_container_exit_code']==0
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
assert subprocess.check_output(['docker','image','inspect',image,'--format','{{.Id}}'],text=True).strip()==image
free=shutil.disk_usage(root.parent).free;mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()}
assert free>2073169920+8*1024**3+1024**2 and mem['MemAvailable']>8*1024**3
root.mkdir();(root/'output').mkdir()
for name,spec in p['files'].items():
 assert Path(name).name==name and hashlib.sha256(spec['text'].encode()).hexdigest()==spec['sha256']
 with (root/name).open('x') as f:f.write(spec['text'])
c=json.loads(p['files']['contract.json']['text']);assert c['required_factor_rows']==9835
for spec in c['cases'][0]['metadata'].values():assert hashlib.sha256((old/spec['name']).read_bytes()).hexdigest()==spec['sha256']
cmd=['docker','run','--detach','--name',root.name,'--restart=no','--pull=never','--gpus','all','--network','none','--user','1000:1000','--env','PYTHONDONTWRITEBYTECODE=1']
factor=Path('/home/lbin/rbf-original1337-four-raw-factor-source-stable-20261028')
reference=Path('/home/lbin/rbf-teacher-final-model-reference-20261028')
for src,dst,ro in [(root,'/job',True),(root/'output','/output',False),(factor,'/factor-source',True),
 (old/'runtime','/reader',True),(reference,'/reference',True),(old,'/metadata/0060',True),
 (Path('/home/lbin/rbf-teacher-rank6-compact-20261015/collected/rank-6/0060'),'/sample/0060',True)]:
 cmd+=['--mount','type=bind,src='+str(src)+',dst='+dst+(',readonly' if ro else '')]
cmd+=['--entrypoint','/usr/bin/python3.12',image,'-B','/job/entry.py','--contract','/job/contract.json','--contract-sha256',p['files']['contract.json']['sha256']]
proof=dict(at=time.time(),target_audit=p['target_audit'],disk_free=free,MemAvailable=mem['MemAvailable'],CPU_affinity_observed=sorted(os.sched_getaffinity(0)),new_resource_caps=False,teacher_targets_reexecuted=False,automatic_retry=False,command=cmd)
(root/'launch-admission.json').write_text(json.dumps(proof,indent=2)+'\n')
r=subprocess.run(cmd,capture_output=True,text=True);proof.update(actual_launch_exit_code=r.returncode,container_ID=r.stdout.strip(),stderr=r.stderr)
(root/'launch-observation.json').write_text(json.dumps(proof,indent=2)+'\n');assert r.returncode==0,r.stderr
print(json.dumps(proof))
'''

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--launch',action='store_true');ap.add_argument('--output',type=Path);a=ap.parse_args()
 ready=target_admitted()
 if ready is None:
  print(json.dumps(dict(ready=False,reason='Existing0060 full target pipeline not yet observed exited0 and source-qualified',new_task_started=False)));return
 if not a.launch:print(json.dumps(dict(ready=True,target_audit=ready,new_task_started=False)));return
 assert a.output and not a.output.exists() and a.output.is_relative_to(B)
 prep=json.loads((HERE/'preparation.json').read_bytes());entry=HERE/'run_first0060_compact_factors_once.py';contract=HERE/'contract.json'
 assert sha(entry)==prep['entry_SHA'] and sha(contract)==prep['contract_SHA']
 marker=HERE/'first-factor-launch-request.json'
 with marker.open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),target_audit=ready,entry_SHA=sha(entry),contract_SHA=sha(contract),automatic_retry=False),f,indent=2)
 payload=dict(files={n:dict(text=p.read_text(),sha256=sha(p)) for n,p in [('entry.py',entry),('contract.json',contract)]},target_audit=ready)
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True)
 with a.output.open('x') as f:json.dump(dict(actual_SSH_exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr,automatic_retry=False),f,indent=2)
 assert r.returncode==0,r.stderr;print(r.stdout)

if __name__=='__main__':main()
