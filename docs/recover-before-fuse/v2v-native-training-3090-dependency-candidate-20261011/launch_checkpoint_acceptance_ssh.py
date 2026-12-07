"""Launch one immutable complete checkpoint CPU audit after registered-byte readback."""
import argparse,hashlib,json,shlex,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REMOTE=r'''
import os,sys,json,hashlib,subprocess,datetime,shutil
from pathlib import Path
s=json.load(sys.stdin);root=Path(s['stage_root']);assert root.parent==Path.home()/'rbf-independent-native-20261011' and not root.is_symlink()
training=Path(s['training_root']);assert training.parent==root/('checkpoint-'+s['task_id'])
assert shutil.disk_usage(root).free>2*1024**3
mem=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines());assert int(mem['MemAvailable'].split()[0])>3*1024**2
readback=json.loads((training.parent/'independent-byte-readback.json').read_text());assert readback['task_id']==s['task_id'] and readback['all_registered_bytes_independently_read'] and readback['receipt_checkpoint_plan_archive_bindings_verified']
for name,digest in s['tool_sha256'].items():assert hashlib.sha256((root/'independent-tools'/name).read_bytes()).hexdigest()==digest
launch=root/'independent-launch.json';fd=os.open(str(launch),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
record={'task_id':s['task_id'],'seed':s['seed'],'state':'launch_intent','started_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'CPU_count':1,'address_space_limit_bytes':2147483648,'scientific_acceptance':False}
with os.fdopen(fd,'w') as f:json.dump(record,f)
wrapper=root/'independent-supervisor.py';wrapper.write_text(s['supervisor']);request=root/'independent-request.json';request.write_text(json.dumps(s))
with (root/'independent-process.log').open('x') as log:
 p=subprocess.Popen(['/home/lbin/miniconda3/envs/py38/bin/python',str(wrapper),str(request)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'task_id':s['task_id'],'seed':s['seed'],'supervisor_pid':p.pid,'stage_root':str(root),'state':'spawned_not_accepted'}))
'''
SUPERVISOR=r'''
import os,sys,json,resource,subprocess,datetime,time
from pathlib import Path
s=json.loads(Path(sys.argv[1]).read_text());root=Path(s['stage_root']);record=json.loads((root/'independent-launch.json').read_text())
def save():
 p=root/'independent-launch.tmp';p.write_text(json.dumps(record,indent=2)+'\n');p.replace(root/'independent-launch.json')
os.environ.update(CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});resource.setrlimit(resource.RLIMIT_AS,(2147483648,2147483648))
record.update(supervisor_pid=os.getpid(),supervisor_start_ticks=Path('/proc/self/stat').read_text().split()[21],state='starting',affinity=sorted(os.sched_getaffinity(0)));save()
try:
 inputs=root/'inputs';semantic=json.loads((inputs/'bundle-plan.json').read_text())['semantic'];training=Path(s['training_root']);out=root/'independent-numeric';assert not out.exists()
 cmd=[sys.executable,'-u',str(root/'independent-tools/verify_native_checkpoint_relocated.py'),'--seed',str(s['seed']),'--data',str(inputs/'rows'),'--admitted-data-root',s['admitted_data_root'],'--manifest-sha256',semantic['manifest_sha256'],'--row-admission',str(inputs/'row-admission.json'),'--row-admission-sha256',semantic['row_admission_sha256'],'--partition',str(inputs/'partition.json'),'--partition-sha256',semantic['partition_sha256'],'--training',str(training),'--receipt-sha256',s['receipt_sha256'],'--source-root',str(inputs/'source'),'--reference',str(root/'independent-tools/reference.py'),'--output',str(out)]
 p=subprocess.Popen(cmd);record.update(state='running',child_pid=p.pid,command=cmd);save();code=p.wait();record.update(state='completed' if code==0 else 'failed',exit_code=code,finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),peak_child_RSS_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss);save()
except BaseException as e:
 record.update(state='failed',error_type=type(e).__name__,error=str(e));save();raise
'''
def main():
 p=argparse.ArgumentParser();p.add_argument('seed',type=int,choices=[1337,2027,3407]);seed=p.parse_args().seed
 proofpath=ROOT/f'seed{seed}-checkpoint-SSH112-readback.json'
 if not proofpath.exists():print(json.dumps({'seed':seed,'state':'waiting_for_complete_registered_checkpoint_readback','launched':False}));return
 b=json.loads(proofpath.read_text());assert b['all_registered_bytes_independently_read'] and b['receipt_checkpoint_plan_archive_bindings_verified']
 job=json.loads((ROOT/'submission.json').read_text())['jobs'][str(seed)];assert b['task_id']==job['task_id']
 staged=json.loads((ROOT/f'seed{seed}-independent-input-SSH112-staged.json').read_text());assert staged['stage_root']==b['stage_root']
 mapping=next(x for x in json.loads((ROOT/'relocated-checker-binding-tests.json').read_text())['cases'] if x['seed']==seed)
 checker=ROOT/'verify_native_checkpoint_relocated.py';assert hashlib.sha256(checker.read_bytes()).hexdigest()==staged['tool_sha256'][checker.name]
 request={'task_id':job['task_id'],'seed':seed,'stage_root':b['stage_root'],'training_root':b['training_root'],'receipt_sha256':b['registered_artifacts']['receipt']['sha256'],'admitted_data_root':mapping['original_admitted_data_root'],'tool_sha256':staged['tool_sha256'],'supervisor':SUPERVISOR}
 result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(request),text=True,capture_output=True,timeout=60)
 if result.returncode:raise RuntimeError(result.stderr[-2000:])
 out=json.loads(result.stdout)
 with (ROOT/f'seed{seed}-independent-SSH112-launch.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
 print(json.dumps(out))
if __name__=='__main__':main()
