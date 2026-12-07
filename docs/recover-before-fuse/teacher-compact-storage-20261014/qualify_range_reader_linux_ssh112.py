"""Bounded synthetic software qualification; no experiment data mounted."""
import base64, hashlib, json, pathlib, shlex, subprocess
HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parents[2]
REMOTE='/home/lbin/rbf-range-reader-linux-controls-20261015-v2'
IMAGE='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
JOB=r"""
import pathlib,os,json,hashlib,subprocess,sys,resource,time,signal
signal.alarm(240)
root=pathlib.Path('/job');out=pathlib.Path('/output');cg=pathlib.Path('/sys/fs/cgroup')
contract=json.loads((root/'contract.json').read_bytes())
assert os.sched_getaffinity(0)=={2}
assert (cg/'memory.max').read_text().strip()==str(2*1024**3)
assert (cg/'memory.swap.max').read_text().strip()=='0'
quota,period=map(int,(cg/'cpu.max').read_text().split());assert quota==period
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['NVIDIA_VISIBLE_DEVICES']=='void'
assert not list(pathlib.Path('/dev').glob('nvidia*'))
resource.setrlimit(resource.RLIMIT_FSIZE,(64*1024**2,64*1024**2))
for name,sha in contract['pins'].items():
 assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha
wheels=sorted((root/'wheels').glob('*.whl'));assert len(wheels)==2
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--no-compile','--no-cache-dir','--target','/output/deps',*[str(p) for p in wheels]],check=True)
env=dict(os.environ,PYTHONPATH='/output/deps',RBF_CONTROL_OUTPUT='/output/controls.json',PYTHONDONTWRITEBYTECODE='1')
result=subprocess.run([sys.executable,str(root/contract['test'])],env=env)
controls=json.loads((out/'controls.json').read_bytes())
assert result.returncode==0 and controls['failures']==0 and controls['errors']==0
assert controls['tests_run']==13
controls['original_test_scope']=controls['scope']
controls['scope']='Linux bounded synthetic software controls only; not real teacher SQLite, compaction, frozen numerical or scientific qualification'
controls['environment_contract']={'CPU_affinity':[2],'RAM_bytes':2*1024**3,'swap_bytes':0,'CUDA_disabled':True,'network_disabled':True,'image':contract['image'],'python':sys.version,'disk_contract_bytes':64*1024**2}
controls['cgroup_memory_peak_bytes']=int((cg/'memory.peak').read_text())
controls['output_tree_bytes']=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
assert controls['output_tree_bytes']<64*1024**2
assert controls['cgroup_memory_peak_bytes']<2*1024**3
controls['source_pins']=contract['pins'];controls['status']='completed'
raw=json.dumps(controls,indent=2).encode();(out/'linux-controls.json').write_bytes(raw)
(out/'terminal.json').write_text(json.dumps({'status':'completed','result_sha256':hashlib.sha256(raw).hexdigest(),'scientific_acceptance':False}))
"""
SUPERVISOR=r"""
import sys,json,pathlib,hashlib,base64,subprocess,os,shutil,datetime
p=json.load(sys.stdin);root=pathlib.Path(p['root'])
assert not root.exists() and not root.is_symlink()
assert shutil.disk_usage(root.parent).free>8*1024**3+64*1024**2
mem=dict(line.split(':',1) for line in pathlib.Path('/proc/meminfo').read_text().splitlines())
assert int(mem['MemAvailable'].split()[0])*1024>8*1024**3
assert os.cpu_count()>=3
for name in ('rbf-teacher-remaining-archive-inventory-20261015','rbf-teacher-sequence0010-numeric-20261015'):
 r=subprocess.run(['docker','inspect','--format','{{.HostConfig.CpusetCpus}}',name],capture_output=True,text=True,check=True)
 assert r.stdout.strip() in ('0','1')
root.mkdir();(root/'output').mkdir()
for name,v in p['files'].items():
 path=root/name
 assert not pathlib.PurePosixPath(name).is_absolute() and '..' not in pathlib.PurePosixPath(name).parts
 data=base64.b64decode(v['data'],validate=True);assert hashlib.sha256(data).hexdigest()==v['sha256']
 path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
(root/'contract.json').write_text(json.dumps(p['contract']))
cmd=['timeout','--signal=TERM','--kill-after=10','300','docker','run','--name',root.name,'--user',str(os.getuid())+':'+str(os.getgid()),'--cpuset-cpus','2','--cpus','1','--memory','2g','--memory-swap','2g','--pids-limit','64','--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges','--tmpfs','/tmp:rw,nosuid,nodev,size=64m','--env','CUDA_VISIBLE_DEVICES=','--env','NVIDIA_VISIBLE_DEVICES=void','--env','PYTHONDONTWRITEBYTECODE=1','--volume',str(root)+':/job:ro','--volume',str(root/'output')+':/output:rw','--entrypoint','python3',p['image'],'/job/job.py']
with (root/'progress.log').open('x') as log:
 run=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
terminal={'returncode':run.returncode,'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'remote_root':str(root),'scientific_acceptance':False}
(root/'supervisor-terminal.json').write_text(json.dumps(terminal));print(json.dumps(terminal))
"""

def main():
 out=HERE/'range-reader-linux-launch-20261015-v2.json'
 if out.exists():raise FileExistsError('preserve prior attempt; inspect its terminal')
 paths=[HERE/'range_sqlite_candidate.py',HERE/'check_range_sqlite_candidate.py',ROOT/'tools/event_track_v2x/verify_compact_teacher_collection.py',ROOT/'tools/event_track_v2x/compact_teacher_reader.py']
 files={str(p.relative_to(ROOT)):p.read_bytes() for p in paths}
 for p in pathlib.Path('/private/tmp/rbf-range-reader-linux-wheels-20261015').glob('*.whl'):files['wheels/'+p.name]=p.read_bytes()
 assert len(files)==6
 files['job.py']=JOB.encode();pins={n:hashlib.sha256(v).hexdigest() for n,v in files.items()}
 contract={'pins':pins,'test':str((HERE/'check_range_sqlite_candidate.py').relative_to(ROOT)),'image':IMAGE,'scientific_acceptance':False}
 payload={'root':REMOTE,'image':IMAGE,'contract':contract,'files':{n:{'data':base64.b64encode(v).decode(),'sha256':pins[n]} for n,v in files.items()}}
 result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -u -c '+shlex.quote(SUPERVISOR)],input=json.dumps(payload),text=True,capture_output=True,timeout=330)
 terminal=json.loads(result.stdout.strip()) if result.returncode==0 else {}
 record={'returncode':result.returncode,'software_job_returncode':terminal.get('returncode'),'stdout':result.stdout,'stderr':result.stderr,'payload_bytes':sum(len(v) for v in files.values()),'source_pins':pins,'image':IMAGE,'remote_root':REMOTE,'scientific_acceptance':False,'real_large_database_qualified':False}
 out.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
 if result.returncode or terminal.get('returncode')!=0:raise SystemExit(result.returncode or 1)
if __name__=='__main__':main()
