import hashlib,json,os,subprocess,sys
from pathlib import Path
from clearml import Task

name='teacher2027 A100 separate four GPU preparation and sealed CPU oracle admission once'
task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name=name,reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False)
task.reload()
assert task.data.last_worker=='10.100.34.18-A100:gpu4,5,6,7'
cache=Path('/clearml_agent_cache')
out=cache/('teacher2027-process-gate-'+task.id)
out.mkdir(mode=0o755)
work=out/'child'
work.mkdir()
os.chown(work,65534,65534)
outside=out/'external-canary'
outside.mkdir(mode=0o755)
os.chown(outside,65534,65534)
sentinel=outside/'sentinel'
sentinel.write_bytes(b"external write canary")
os.chown(sentinel,65534,65534)
sentinel.chmod(0o644)
assert not (outside/'new').exists()
root=Path('/teacher2027-original')
alias=cache/'rbf-teacher2027-production-ee2b5167a542488e91292b7c68c47b8c'
lines=Path('/proc/self/mountinfo').read_text().splitlines()
for p in (root,alias):
    row=next(r for r in lines if r.split()[4]==str(p))
    assert 'ro' in row.split()[5].split(',') and ' - xfs ' in row
for name,source in FILES.items():
    path=out/name
    path.write_text(source)
    path.chmod(0o644)
proof=subprocess.run([sys.executable,'-IB',str(out/'prep.py')],capture_output=True,text=True,
                     close_fds=True,stdin=subprocess.DEVNULL,timeout=180)
report=dict(task=task.id,synthetic_only=True,prep_exit=proof.returncode,prep_stdout=proof.stdout,prep_stderr=proof.stderr,read_only_paths=list(map(str,(root,alias))),numeric=False,descendant_ok=False)
cmd=[sys.executable,'-IB',str(out/'restrict_child.py'),'--writable',str(work),'--',sys.executable,'-IB',str(out/'control.py')]
env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':str(work),'TMPDIR':str(work),'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1'}
for key in ('LD_LIBRARY_PATH','CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES'):
    if key in os.environ:env[key]=os.environ[key]
if proof.returncode == 0:
    report['prep']=json.loads(proof.stdout.splitlines()[-1])
for mode in (('negative','positive') if proof.returncode == 0 else ()):
    result=subprocess.run([*cmd,mode,str(work)],stdin=subprocess.DEVNULL,capture_output=True,close_fds=True,env=env,timeout=180)
    report['negative_exit' if mode=='negative' else 'actual_exit']=result.returncode
    report[mode+'_stdout']=result.stdout.decode(errors='replace')
    report[mode+'_stderr']=result.stderr.decode(errors='replace')
if report.get('actual_exit')==0:
    witness=json.loads(report['positive_stdout'].splitlines()[-1])
    assert witness['sha256']==hashlib.sha256((work/'witness.bin').read_bytes()).hexdigest()
    assert sentinel.read_bytes()==b"external write canary" and not (outside/'new').exists()
    report.update(witness)
    report['external_sentinel_unchanged']=True
report['pass']=report['prep_exit']==0 and report.get('actual_exit')==0 and report.get('negative_exit')==37 and report['descendant_ok']
p=out/'admission.json'
p.write_text(json.dumps(report,indent=2))
assert task.upload_artifact('admission',artifact_object=p,wait_on_upload=True,retries=0)
print(json.dumps(report),flush=True)
task.close()
if not report['pass']:raise SystemExit(1)
