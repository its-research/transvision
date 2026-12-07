"""Independent stored-output verification after the real producer terminates.

No producer codec, APSW, indexed_gzip or model reference is imported/mounted.
The current producer must finish successfully before this can create a job.
"""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import launch_rank2_range_binding_scan_ssh112 as scanner

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
REMOTE='/home/lbin/rbf-independent-rank2-0002-storage-readback-20261015'

JOB=r'''
import pathlib,os,sys,json,hashlib,signal,resource,time
p=json.load(sys.stdin);root=pathlib.Path('/job');out=pathlib.Path('/output')
c=json.loads((root/'readback-contract.json').read_bytes());cg=pathlib.Path('/sys/fs/cgroup')
assert os.sched_getaffinity(0)=={2}
assert (cg/'memory.max').read_text().strip()==str(2*1024**3)
assert (cg/'memory.swap.max').read_text().strip()=='0'
quota,period=map(int,(cg/'cpu.max').read_text().split());assert quota==period
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['NVIDIA_VISIBLE_DEVICES']=='void'
assert not list(pathlib.Path('/dev').glob('nvidia*'))
resource.setrlimit(resource.RLIMIT_FSIZE,(8*1024**3,8*1024**3))
def deadline(*args):raise TimeoutError('original four-hour independent readback wall reached')
signal.signal(signal.SIGALRM,deadline);signal.alarm(14400)
for name,sha in p['source_pins'].items():
 assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha
from verify_virtual_teacher_storage import verify,pinned
stored=pathlib.Path('/stored')
proof=pinned(stored/'storage-qualification.json',c['qualification_sha256'])
encoding=proof['encoding']
assert type(encoding['stored_bytes']) is int and 0<encoding['stored_bytes']<=8*1024**3
assert (stored/'compact.sqlite.gz').stat().st_size==encoding['stored_bytes']
scratch=out/'scratch';scratch.mkdir()
def progress(value):
 value.update(observed_at=time.time(),memory_current_bytes=int((cg/'memory.current').read_text()))
 print(json.dumps(value),flush=True)
try:
 result=verify(stored,qualification_sha256=c['qualification_sha256'],
     binding_path=root/'binding.json',binding_file_sha256=c['binding_file_sha256'],
     scratch_parent=scratch,max_scratch_bytes=8*1024**3,min_free_bytes=8*1024**3,progress=progress)
 assert not any(scratch.iterdir())
 assert 'compact_witness_codec' not in sys.modules and 'original_lossless_compaction' not in sys.modules
 result.update(memory_peak_bytes=int((cg/'memory.peak').read_text()),source_pins=p['source_pins'],
     producer_codec_imported=False,status='completed')
 raw=json.dumps(result,indent=2).encode();assert len(raw)<1024**2
 with (out/'independent-storage.json').open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
 terminal={'status':'completed','result_sha256':hashlib.sha256(raw).hexdigest(),'scientific_acceptance':False}
except BaseException as exc:
 terminal={'status':'failed','error_type':type(exc).__name__,'error':str(exc),'scientific_acceptance':False}
 (out/'terminal.json').write_text(json.dumps(terminal));raise
else:
 (out/'terminal.json').write_text(json.dumps(terminal))
'''


def programs():
    supervisor=scanner.SUPERVISOR.replace('(1024**2,1024**2)','(8*1024**3,8*1024**3)')
    supervisor=supervisor.replace("'--network','host'","'--network','none'")
    anchor=" '--volume',str(root)+':/job:ro'"
    assert supervisor.count(anchor)==1
    supervisor=supervisor.replace(anchor," '--volume',p['stored_root']+':/stored:ro',\n"+anchor)
    deploy=scanner.DEPLOY
    start=deploy.index("prior=pathlib.Path(contract['predecessor']['remote_root'])")
    stop=deploy.index('assert shutil.disk_usage',start)
    gate=r'''def bounded_metadata(path):
 path=pathlib.Path(path).absolute()
 assert path.is_file() and 0<path.stat().st_size<=1024**2,'ordinary bounded producer metadata required'
 assert not any(q.is_symlink() for q in (path,*path.parents)),'producer metadata symlink refused'
 return path.read_bytes()
prior=pathlib.Path(p['stored_root']).parent
assert not pathlib.Path('/proc/949213').exists(),'virtual storage producer still active'
assert json.loads(bounded_metadata(prior/'supervisor-terminal.json'))['returncode']==0
job=json.loads(bounded_metadata(prior/'output/job-terminal.json'));assert job['status']=='completed'
qualified=pathlib.Path(p['stored_root'])
proof_raw=bounded_metadata(qualified/'storage-qualification.json')
assert hashlib.sha256(proof_raw).hexdigest()==contract['qualification_sha256']==job['storage_result_sha256']
proof=json.loads(proof_raw);encoded=proof['encoding']
assert type(encoded['stored_bytes']) is int and 0<encoded['stored_bytes']<=8*1024**3
assert type(encoded['decoded_bytes']) is int and 0<encoded['decoded_bytes']<=8*1024**3
assert (qualified/'compact.sqlite.gz').stat().st_size==encoded['stored_bytes']
terminal=json.loads(bounded_metadata(qualified/'terminal.json'))
assert terminal['status']=='completed' and terminal['own_verified_compact_scratch_released'] is True
assert terminal['storage_qualification_sha256']==contract['qualification_sha256']
assert not (qualified/'compact.sqlite').exists(),'verified producer scratch release required'
'''
    # stored_root points to producer/output/qualified; its supervisor is two
    # parents above it, not under the output directory.
    gate=gate.replace("prior=pathlib.Path(p['stored_root']).parent", "prior=pathlib.Path(p['stored_root']).parents[1]")
    deploy=deploy[:start]+gate+deploy[stop:]
    deploy=deploy.replace("c['min_disk_free_reserve_bytes']+1024**2", "c['min_disk_free_reserve_bytes']+8*1024**3+c['other_reserved_bytes']")
    deploy=deploy.replace('scan-contract.json','readback-contract.json')
    deploy=deploy.replace("'inventory_predecessor_completed':True", "'virtual_storage_producer_completed':True")
    deploy=deploy.replace("'request':p['request']}","'request':p['request'],'stored_root':p['stored_root']}")
    compile(JOB,'independent_readback_job','exec');compile(supervisor,'independent_readback_supervisor','exec');compile(deploy,'independent_readback_deploy','exec')
    return supervisor,deploy


def main():
    out=HERE/'independent-real-virtual-readback-launch-20261015.json'
    if out.exists():raise FileExistsError('prior launch preserved; inspect its handle')
    contract=json.loads((HERE/'independent-real-virtual-readback-contract-20261015.json').read_bytes())
    assert contract['deployment_ready'] is True,'producer terminal/readback evidence not admitted'
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==contract['launcher_source_sha256']
    binding=Path(contract['binding_path']).read_bytes()
    assert hashlib.sha256(binding).hexdigest()==contract['binding_file_sha256']
    paths=[ROOT/'tools/event_track_v2x'/name for name in
        ('verify_virtual_teacher_storage.py','compact_teacher_reader.py','verify_compact_teacher_collection.py')]
    files={path.name:path.read_bytes() for path in paths}
    for name,expected in contract['verifier_source_pins'].items():
        assert hashlib.sha256(files[name]).hexdigest()==expected
    supervisor,deploy=programs();files.update({'binding.json':binding,'job.py':JOB.encode(),'supervisor.py':supervisor.encode()})
    pins={name:hashlib.sha256(raw).hexdigest() for name,raw in files.items()}
    payload={'root':REMOTE,'stored_root':contract['stored_root'],'contract':contract,'source_pins':pins,
        'request':{'source_pins':pins},'files':{name:{'data':base64.b64encode(raw).decode(),'sha256':pins[name]} for name,raw in files.items()}}
    run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112',
        'python3 -u -c '+shlex.quote(deploy)],input=json.dumps(payload),capture_output=True,text=True,timeout=30)
    record={'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,'source_pins':pins,
        'remote_root':REMOTE,'scientific_acceptance':False,'full_teacher_target_acceptance':False}
    out.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
    if run.returncode:raise SystemExit(run.returncode)


if __name__=='__main__':main()
