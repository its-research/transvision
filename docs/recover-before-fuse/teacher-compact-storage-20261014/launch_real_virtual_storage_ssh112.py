"""Qualify the original70GB teacher member without materializing it.

Requires completed byte-scan proof and qualified immutable software/runtime.
No reference-export gate is bypassed; this establishes storage fidelity only.
"""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import launch_rank2_range_binding_scan_ssh112 as scanner

HERE=Path(__file__).resolve().parent
REMOTE='/home/lbin/rbf-teacher-rank2-0002-virtual-storage-20261015'
CODE_ROOT='/home/lbin/rbf-virtual-storage-pipeline-controls-20261015'

JOB=r'''
import sys,os,json,pathlib,hashlib,signal,resource,time,zipfile
p=json.load(sys.stdin);root=pathlib.Path('/job');out=pathlib.Path('/output');code=pathlib.Path('/code')
c=json.loads((root/'qualification-contract.json').read_bytes())
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024**2),b''):h.update(block)
 return h.hexdigest()
cg=pathlib.Path('/sys/fs/cgroup')
assert os.sched_getaffinity(0)=={0}
assert (cg/'memory.max').read_text().strip()==str(2*1024**3)
assert (cg/'memory.swap.max').read_text().strip()=='0'
quota,period=map(int,(cg/'cpu.max').read_text().split());assert quota==period
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['NVIDIA_VISIBLE_DEVICES']=='void'
assert not list(pathlib.Path('/dev').glob('nvidia*'))
resource.setrlimit(resource.RLIMIT_FSIZE,(8*1024**3,8*1024**3))
def deadline(*args):raise TimeoutError('original four-hour storage qualification wall reached')
signal.signal(signal.SIGALRM,deadline);signal.alarm(14400)
for name,digest in p['source_pins'].items():assert sha(root/name)==digest
assert sha(code/'output/linux-controls.json')==c['software_result_sha256']
software=json.loads((code/'output/linux-controls.json').read_bytes())
assert software['status']=='completed' and software['total_software_controls']==29
for name,digest in software['source_pins'].items():assert sha(code/name)==digest
# Reuse installed binaries only after comparing their code/data bytes to the
# pinned binary wheels. Pip-generated metadata is not an importable module.
deps=code/'output/deps';expected=set();generated=set()
for wheel in (code/'wheels').glob('*.whl'):
 with zipfile.ZipFile(wheel) as archive:
  for item in archive.infolist():
   if item.is_dir():continue
   name=item.filename;assert not pathlib.PurePosixPath(name).is_absolute() and '..' not in pathlib.PurePosixPath(name).parts
   expected.add(name);target=deps/name
   assert target.is_file() and not target.is_symlink()
   if not name.endswith('.dist-info/RECORD'):
    with archive.open(item) as stream:
     h=hashlib.sha256()
     for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
    assert sha(target)==h.hexdigest()
   if name.endswith('.dist-info/METADATA'):
    prefix=name.rsplit('/',1)[0]
    generated.update(prefix+'/'+leaf for leaf in ('INSTALLER','REQUESTED','direct_url.json'))
actual={str(path.relative_to(deps)) for path in deps.rglob('*') if path.is_file()}
assert actual==expected|generated|{'bin/apsw'}
assert not any(path.is_symlink() for path in deps.rglob('*'))
sys.path.insert(0,str(deps));sys.path.insert(0,str(code/'docs/recover-before-fuse/teacher-compact-storage-20261014'))
from range_sqlite_candidate import canonical,digest,http_range_fetcher
from run_virtual_teacher_storage_qualification import qualify
binding_raw=(root/'binding.json').read_bytes();assert digest(binding_raw)==c['binding_file_sha256']
binding=json.loads(binding_raw);assert digest(canonical(binding))==c['binding_canonical_sha256']
def progress(value):
 value.update(observed_at=time.time(),memory_current_bytes=int((cg/'memory.current').read_text()))
 print(json.dumps(value),flush=True)
try:
 fetch=http_range_fetcher(p['url'],p['token'],expected_bytes=c['archive_bytes'])
 result=qualify(binding,binding_sha256=c['binding_canonical_sha256'],
     expected_task_id=c['task_id'],expected_archive_sha256=c['archive_sha256'],
     expected_scan_source_pins=c['expected_scan_source_pins'],member_name=c['member_name'],
     fetch=fetch,destination=out/'qualified',max_compact_bytes=8*1024**3,
     min_free_bytes=8*1024**3,progress=progress)
 terminal={'status':'completed','memory_peak_bytes':int((cg/'memory.peak').read_text()),
     'storage_result_sha256':sha(out/'qualified/storage-qualification.json'),
     'scientific_acceptance':False,'full_teacher_target_acceptance':False}
except BaseException as exc:
 terminal={'status':'failed','error_type':type(exc).__name__,
     'error':str(exc).replace(p['token'],'[REDACTED]'),'scientific_acceptance':False}
 (out/'job-terminal.json').write_text(json.dumps(terminal));raise
else:
 (out/'job-terminal.json').write_text(json.dumps(terminal))
'''


def programs():
    supervisor=scanner.SUPERVISOR.replace("'--cpuset-cpus','2'","'--cpuset-cpus','0'")
    supervisor=supervisor.replace("(1024**2,1024**2)","(8*1024**3,8*1024**3)")
    anchor=" '--volume',str(root)+':/job:ro'"
    assert supervisor.count(anchor)==1
    supervisor=supervisor.replace(anchor," '--volume',p['code_root']+':/code:ro',\n"+anchor)
    deploy=scanner.DEPLOY.replace("assert 2 in os.sched_getaffinity(0)","assert 0 in os.sched_getaffinity(0)")
    start=deploy.index("prior=pathlib.Path(contract['predecessor']['remote_root'])")
    stop=deploy.index('assert shutil.disk_usage',start)
    gate=r'''prior=pathlib.Path(contract['predecessor']['remote_root'])
assert not pathlib.Path('/proc/947199').exists(),'original byte scanner still active'
assert json.loads((prior/'supervisor-terminal.json').read_bytes())['returncode']==0
assert json.loads((prior/'output/terminal.json').read_bytes())['status']=='completed'
assert hashlib.sha256((prior/'output/range-binding.json').read_bytes()).hexdigest()==contract['binding_file_sha256']
runtime=pathlib.Path(p['code_root'])
assert json.loads((runtime/'supervisor-terminal.json').read_bytes())['returncode']==0
assert hashlib.sha256((runtime/'output/linux-controls.json').read_bytes()).hexdigest()==contract['software_result_sha256']
'''
    deploy=deploy[:start]+gate+deploy[stop:]
    deploy=deploy.replace("c['min_disk_free_reserve_bytes']+1024**2", "c['min_disk_free_reserve_bytes']+2*c['max_compact_bytes']+c['other_reserved_bytes']")
    deploy=deploy.replace('assert 2 not in occupied','assert 0 not in occupied').replace('CPU2 occupied','CPU0 occupied')
    deploy=deploy.replace("scan-contract.json","qualification-contract.json")
    deploy=deploy.replace("'inventory_predecessor_completed':True", "'byte_scan_predecessor_completed':True")
    deploy=deploy.replace("'request':p['request']}","'request':p['request'],'code_root':p['code_root']}")
    compile(JOB,'real_virtual_storage_job','exec');compile(supervisor,'real_virtual_storage_supervisor','exec');compile(deploy,'real_virtual_storage_deploy','exec')
    return supervisor,deploy


def main():
    from clearml import Task
    from clearml.backend_api.session import Session
    from range_sqlite_candidate import canonical
    receipt=HERE/'real-virtual-storage-launch-20261015.json'
    if receipt.exists():raise FileExistsError('existing attempt preserved; inspect its handle')
    contract=json.loads((HERE/'real-virtual-storage-contract-20261015.json').read_bytes())
    assert contract['deployment_ready'] is True
    binding=Path(contract['binding_path']).read_bytes()
    assert hashlib.sha256(binding).hexdigest()==contract['binding_file_sha256']
    assert hashlib.sha256(canonical(json.loads(binding))).hexdigest()==contract['binding_canonical_sha256']
    task=Task.get_task(task_id=contract['task_id'])
    coverage=json.loads((HERE/'teacher1337-full-cohort-coverage-contract.json').read_bytes())
    assert str(task.status)=='completed'
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==coverage['producer_sha256']
    assert task.get_parameters()['General/recipe_sha256']==coverage['recipe_sha256']
    artifact=task.artifacts['replay-rank2']
    assert (artifact.hash,artifact.size)==(contract['archive_sha256'],contract['archive_bytes'])
    supervisor,deploy=programs()
    files={'job.py':JOB.encode(),'supervisor.py':supervisor.encode(),'binding.json':binding}
    pins={name:hashlib.sha256(raw).hexdigest() for name,raw in files.items()}
    token=Session().token
    payload={'root':REMOTE,'code_root':CODE_ROOT,'contract':contract,'source_pins':pins,
        'request':{'url':artifact.url,'token':token,'source_pins':pins},
        'files':{name:{'data':base64.b64encode(raw).decode(),'sha256':pins[name]} for name,raw in files.items()}}
    run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112',
        'python3 -u -c '+shlex.quote(deploy)],input=json.dumps(payload),capture_output=True,text=True,timeout=30)
    record={'returncode':run.returncode,'stdout':run.stdout.replace(token,'[REDACTED]'),
        'stderr':run.stderr.replace(token,'[REDACTED]'),'source_pins':pins,'remote_root':REMOTE,
        'software_runtime_root':CODE_ROOT,'launcher_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scientific_acceptance':False,'full_teacher_target_acceptance':False}
    receipt.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
    if run.returncode:raise SystemExit(run.returncode)


if __name__=='__main__':main()
