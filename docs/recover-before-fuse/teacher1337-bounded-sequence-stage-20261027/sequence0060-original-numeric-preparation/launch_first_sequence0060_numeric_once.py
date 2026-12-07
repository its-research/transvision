"""First full numeric attempt for0060; not a retry of0010 or teacher3407."""
from pathlib import Path
import json,hashlib,subprocess,shlex,datetime
P=Path(__file__).resolve().parent
ROOT='/home/lbin/rbf-teacher1337-sequence0060-original-prepared-20261028T0025'
REMOTE=r"""
from pathlib import Path
import os,sys,json,hashlib,subprocess,shutil,time
p=json.load(sys.stdin);root=Path(p['root']);image=p['image'];name='rbf-teacher1337-seq0060-original-numeric-20261028'
pre=json.loads((root/'sources-only-preflight-terminal.json').read_text());assert pre['returncode']==0 and pre['numeric_started'] is False
observed=json.loads(pre['stdout']);assert observed['whole_schedule_order_and_SHA_passed'] is True and observed['events']==203
assert observed['original_input_files_current_SHA']==32692 and observed['frozen_oracle_sources_current_SHA']==51
for filename,pin in p['files'].items():
 f=root/filename;assert f.is_file() and not f.is_symlink() and hashlib.sha256(f.read_bytes()).hexdigest()==pin
contract=json.loads((root/'sequence0060-original-numeric-contract.json').read_text());assert contract['sequence_id']=='0060' and contract['expected_events']==203
assert contract['task_id']=='da292c8e4a084b689f8b1daedbc42cbd'
assert not (root/'numeric-launch-once.json').exists()
assert name not in subprocess.check_output(['docker','ps','-a','--format','{{.Names}}'],text=True).splitlines()
active_names=set(subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines())
assert active_names<={'rbf-teacher1337-seq0079-original-numeric-20261027','rbf-teacher1337-seq0032-original-numeric-20261027','rbf-teacher1337-seq0047-original-numeric-20261027'},'unadmitted active112 containers; preserve them and re-evaluate'
# The admitted0079 uses a disjoint read-only sample and separate0.799GB scratch.
# Its already allocated space is reflected in current free, so do not count it twice.

assert subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',image],text=True).strip()==image
mem={x.split(':')[0]:int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()};assert mem['MemAvailable']>8*1024**3
free=shutil.disk_usage(root).free;assert free>2073169920+8*1024**3
inputs=Path('/home/lbin/rbf-teacher-seed1337-inputs-bounded-20261015');sample=Path('/home/lbin/rbf-teacher-rank6-compact-20261015/collected/rank-6/0060');R='/Volumes/Data/test/recover-before-fuse'
cmd=['docker','run','--pull=never','--name',name,'--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--user=1000:1000','--workdir=/output']
for src,dst,ro in [(root/'namespace',R,True),(inputs/'artifacts',R+'/artifacts',True),(inputs/'receipts',R+'/receipts',True),(inputs,'/inputs',True),(sample,'/sample',True),(root,'/job',True),(root/'runtime','/runtime',True),(root/'output','/output',False)]:
 cmd+=['--mount','type=bind,src='+str(src)+',dst='+dst+(',readonly' if ro else '')]
cmd+=['--entrypoint=/usr/bin/python3.12',image,'-B','/job/run_sequence0060_frozen_numeric.py','--contract','/job/sequence0060-original-numeric-contract.json','--contract-sha256',p['files']['sequence0060-original-numeric-contract.json'],'--output','/output/verification']
assert not any(x.startswith(('--cpus','--cpuset','--memory','--pids-limit')) for x in cmd)
launch={'at':time.time(),'sequence':'0060','events':203,'first_numerical_attempt':True,'prior0010_failure_retried':False,'teacher3407_modified':False,'automatic_retry':False,'resource_caps_added':False,'MemAvailable':mem['MemAvailable'],'free_bytes':free,'expected_database_scratch_bytes':2073169920,'whole_process_peak_disk_not_yet_qualified':True,'command':cmd,'source_pins':p['files']}
with (root/'numeric-launch-once.json').open('x') as f:json.dump(launch,f,indent=2)
pid=os.fork()
if pid:
 result={'supervisor_pid':pid,'remote_root':str(root),'container_name':name,'stage':'forked_first_numeric_attempt','numeric_accepted':False,'automatic_retry':False}
 (root/'numeric-supervisor.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True);sys.exit(0)
os.setsid();fd=os.open('/dev/null',os.O_RDONLY);os.dup2(fd,0);os.close(fd)
fd=os.open(str(root/'numeric-supervisor.log'),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);os.dup2(fd,1);os.dup2(fd,2);os.close(fd)
try:
 with (root/'numeric-progress.log').open('x') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
 record={'at':time.time(),'observed_container_exit_code':r.returncode,'container_name':name,'sequence':'0060','source_pins':p['files'],'automatic_retry':False,'full46_accepted':False}
 (root/'numeric-supervisor-terminal.json').write_text(json.dumps(record,indent=2)+'\n')
finally:os._exit(0)
"""
def main():
 observed=json.loads((P/'remote-source-preflight-observed.json').read_text());assert observed['SSH_returncode']==0
 assert json.loads(observed['stdout'])['returncode']==0
 names=['sequence0060-original-numeric-contract.json','run_sequence0060_frozen_numeric.py']
 payload={'root':ROOT,'image':'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','files':{n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in names}}
 with (P/'first0060-numeric-launch-local-once.json').open('x') as f:json.dump({'at':datetime.datetime.now().astimezone().isoformat(),'payload':payload,'not0010_retry':True,'teacher3407_modified':False},f,indent=2)
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True)
 receipt={'at':datetime.datetime.now().astimezone().isoformat(),'SSH_observed_exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'numeric_accepted':False,'automatic_retry':False}
 (P/'first0060-numeric-launch-observed.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt));raise SystemExit(r.returncode)
if __name__=='__main__':main()
