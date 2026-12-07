"""Use the existing one-shot full0087 grant; Mac only sends small control metadata."""
from pathlib import Path
import json,subprocess,shlex,datetime
D=Path(__file__).absolute().parent;P=D.parent
assert not (P/'teacher-idle-wait-full0087-control-20261030/once-output').exists()
assert not (P/'teacher-idle-wait-full0087-control-20261030/execution/once-start.json').exists()
marker=D/'idle0087-Linux-full-pair-local-once-start-20261102.json';assert not marker.exists()
supervisor=r'''
from pathlib import Path
import json,sys,subprocess,hashlib,datetime,time,traceback
H=Path(__file__).absolute().parent;OUT=Path('/Volumes/Data/test/recover-before-fuse/idle0087-Linux-pair-work-20261102/once');E=OUT.parent/'execution';E.mkdir()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(n,v):
 with (E/n).open('x') as f:json.dump(v,f,indent=2);f.write('\n')
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(H/'compare_once.py')=='74325f629687b752ffb4bec839175de0fa1b25373451c36807ee16bfab7bd74e'
assert sha(H/'independent_readback.py')=='5136113e45ae45aa1f9caa0588ae73b76e593c051ec0c50d9839d27a40fd1ec0'
start=time.monotonic();save('once-start.json',{'at':now(),'scope':'existing_full0087_idle_wait_once_Linux_port','numeric_entry_SHA256':sha(H/'compare_once.py'),'independent_reader_SHA256':sha(H/'independent_readback.py'),'new_caps':False,'automatic_retry':False})
phase='complete_original_two_phase_pair';numeric=reader=None
try:
 save('numeric-start.json',{'at':now()});numeric=subprocess.run([sys.executable,'-B',str(H/'compare_once.py'),'--output',str(OUT)]).returncode;save('numeric-exit.json',{'at':now(),'exit_code':numeric,'wall_seconds':time.monotonic()-start})
 if numeric==0:
  phase='independent_report_and_SHA_readback';save('readback-start.json',{'at':now()});reader=subprocess.run([sys.executable,'-B',str(H/'independent_readback.py'),'--output',str(OUT)]).returncode;save('readback-exit.json',{'at':now(),'exit_code':reader,'wall_seconds':time.monotonic()-start})
except BaseException:
 save('supervisor-failure.json',{'at':now(),'phase':phase,'traceback':traceback.format_exc(),'automatic_retry':False})
ok=numeric==reader==0;save('terminal.json',{'at':now(),'status':'completed' if ok else 'failed','numeric_exit_code':numeric,'independent_reader_exit_code':reader,'wall_seconds':time.monotonic()-start,'automatic_retry':False,'all_failed_outputs_preserved':True,'new_scientifically_qualified_sequences':0,'formal_same_resource_three_repeat_benchmark':False})
raise SystemExit(0 if ok else 1)
'''
code=r'''
from pathlib import Path
import json,sys,hashlib,subprocess,shutil,datetime
p=json.load(sys.stdin);r=Path('/home/lbin/rbf-approved-idle0087-Linux-pair-candidate-20261102');prep=json.loads((r/'loader-fixed-preparation.json').read_bytes());a=json.loads(p['authority']);assert a['direct_human_reply']=='未授权的授权' and 'teacher3407_idle_wait_full0087_control' in a['approved_existing_request_ids'];assert a['original_single_attempt_limits_retained'] and a['new_failure_not_automatically_retried']
assert json.loads((r/'source-preflight-loader-fix-result.json').read_bytes())['exit']==0
assert not subprocess.check_output(['docker','ps','-q'],text=True).strip()
mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()};assert mem['MemAvailable']>8*1024**3 and mem['MemAvailable']/mem['MemTotal']>=0.3 and shutil.disk_usage(r).free>2*1024**3
ns=Path(prep['namespace']);logical=Path(prep['logical_folder']);f=ns/logical.relative_to('/Volumes/Data/test/recover-before-fuse');grant=json.loads((f/'direct-human-full0087-idle-wait-once.json').read_bytes());assert grant['parent_authorization_SHA256']==hashlib.sha256(p['authority'].encode()).hexdigest()
for name,pin in [('compare_once.py',prep['entry_SHA256']),('independent_readback.py',prep['reader_SHA256'])]:assert hashlib.sha256((f/name).read_bytes()).hexdigest()==pin
assert not (r/'numeric-pair-once-request.json').exists() and not (r/'work/once').exists() and not (r/'work/execution').exists()
(f/'supervise_pair_once.py').write_text(p['supervisor']);(r/'parent-authority.json').write_text(p['authority'])
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb';assert subprocess.check_output(['docker','image','inspect',image,'--format','{{.Id}}'],text=True).strip()==image
cmd=['docker','run','--detach','--name','rbf-approved-idle0087-Linux-full-pair-once-20261102','--restart=no','--pull=never','--read-only','--network=none','--gpus','all','--mount','type=bind,src='+str(ns)+',dst=/Volumes/Data/test/recover-before-fuse,readonly','--mount','type=bind,src='+str(r/'work')+',dst=/Volumes/Data/test/recover-before-fuse/idle0087-Linux-pair-work-20261102','--entrypoint=/usr/bin/python3.12',image,'-B',str(logical/'supervise_pair_once.py')]
record={'at':datetime.datetime.now().astimezone().isoformat(),'parent_request_id':'teacher3407_idle_wait_full0087_control','original_one_shot_slot_consumed':True,'new_numeric_pair_attempt_count':1,'command':cmd,'MemAvailable':mem['MemAvailable'],'disk_free_bytes':shutil.disk_usage(r).free,'automatic_retry':False,'running_teacher_modified':False,'no_new_caps':True,'entry_SHA256':prep['entry_SHA256'],'reader_SHA256':prep['reader_SHA256'],'supervisor_SHA256':hashlib.sha256(p['supervisor'].encode()).hexdigest()}
with (r/'numeric-pair-once-request.json').open('x') as f0:json.dump(record,f0,indent=2)
x=subprocess.run(cmd,text=True,capture_output=True);record.update(docker_launch_exit=x.returncode,container_ID=x.stdout.strip(),stderr=x.stderr)
if x.returncode==0:
 info=json.loads(subprocess.check_output(['docker','inspect',x.stdout.strip()],text=True))[0];record['actual_started_UTC']=info['State']['StartedAt'];record['initial_state']=info['State']
(r/'numeric-pair-launch.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
'''
with marker.open('x') as f:json.dump({'at':datetime.datetime.now().astimezone().isoformat(),'existing_once_scope':'teacher3407_idle_wait_full0087_control','automatic_retry':False},f,indent=2)
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],input=json.dumps({'supervisor':supervisor,'authority':(P/'current-pending-requests-blanket-human-approval-20261101.json').read_text()}),text=True,capture_output=True,timeout=60)
with (D/'idle0087-Linux-full-pair-launch-execution-20261102.json').open('x') as f:json.dump({'SSH_exit':r.returncode,'stdout':r.stdout,'stderr':r.stderr},f,indent=2)
if r.returncode:raise SystemExit(r.stderr)
x=json.loads(r.stdout)
with (D/'idle0087-Linux-full-pair-launch-20261102.json').open('x') as f:json.dump(x,f,indent=2)
if x['docker_launch_exit']:raise SystemExit(x['stderr'])
print(json.dumps({'container_ID':x['container_ID'],'actual_started_UTC':x['actual_started_UTC'],'state':x['initial_state'],'original_once_slot_consumed':True}))
