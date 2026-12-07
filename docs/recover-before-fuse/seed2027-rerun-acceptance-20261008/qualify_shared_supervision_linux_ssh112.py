"""Bounded, offline synthetic rank controls; no real data or experiment retry."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
HELPERS = HERE.parent / 'teacher-compact-storage-20261014'
sys.path.insert(0, str(HELPERS))
import qualify_guard_first_supervisor_linux_ssh112 as lifecycle
from launch_phase_window_sqlite_profile_ssh112 import HARNESS

JOB = r'''
import contextlib,hashlib,io,json,os,resource,sqlite3,sys
from pathlib import Path
p=json.load(sys.stdin);root=Path('/job');out=Path('/output')
assert os.sched_getaffinity(0)=={2}
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['NVIDIA_VISIBLE_DEVICES']=='void'
cg=Path('/sys/fs/cgroup')
assert int((cg/'memory.max').read_text())==2*1024**3
assert int((cg/'memory.swap.max').read_text())==0
quota,period=(cg/'cpu.max').read_text().split();assert int(quota)==int(period)
resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
resource.setrlimit(resource.RLIMIT_FSIZE,(192*1024**2,192*1024**2))
for name,pin in p['source_pins'].items():
 assert hashlib.sha256((root/name).read_bytes()).hexdigest()==pin
(out/'tmp').mkdir();os.environ['TMPDIR']=str(out/'tmp')
sys.path.insert(0,str(root/'rank'))
from check_rank_http_stream_candidate import main
log=io.StringIO()
with contextlib.redirect_stdout(log):main()
lines=log.getvalue().splitlines();result=json.loads(lines[-1])
assert len(result['controls'])==8 and result['real_archive_processed'] is False
result.update(status='completed',source_pins=p['source_pins'],CPU_affinity=[2],
 RAM_bytes=2*1024**3,swap_bytes=0,CUDA_disabled=True,network_disabled=True,
 sqlite_version=sqlite3.sqlite_version,python_version=sys.version,
 memory_peak_bytes=int((cg/'memory.peak').read_text()),real_inputs_mounted=False)
raw=json.dumps(result,indent=2,allow_nan=False).encode()
(out/'result.json').write_bytes(raw)
(out/'terminal.json').write_text(json.dumps({'status':'completed','result_sha256':hashlib.sha256(raw).hexdigest()}))
print(json.dumps(result))
'''


def main():
    receipt = HERE / 'shared-supervision-linux-launch-20261019.json'
    assert not receipt.exists(), 'preserve previous attempt'
    harness = HARNESS.replace(
        " '--mount','type=bind,src=/home/lbin/rbf-virtual-storage-pipeline-controls-20261015,dst=/code,readonly',\n", '')
    assert 'dst=/code' not in harness
    harness=harness.replace('from guard_first_container_supervisor_candidate import supervise','from shared_storage_supervisor_candidate import supervise')
    harness=harness.replace("result=supervise(root=r,", "slot=r/'shared-slot';slot.mkdir()\nresult=supervise(lease_slot=slot,admission_plan={'concurrent_storage_jobs':1,'scratch_bytes':17179869184,'free_floor_bytes':8589934592,'other_reserved_bytes':6442450944,'numeric_reserved_bytes':2147483648,'minimum_available_memory_bytes':8589934592},root=r,")

    files = {'job.py': JOB.encode(), 'harness.py': harness.encode()}
    for name in ('guard_first_container_supervisor_candidate.py', 'exact_container_wall_guard.py'):
        files[name] = (HELPERS / name).read_bytes()
    for name in ('check_rank_http_stream_candidate.py', 'original_forest_rank_job_v3_candidate.py', 'check_bounded_rank_pipeline.py',
                 'verify_original_forest_rank_candidate.py', 'verify_original_forest_rank_v2_candidate.py',
                 'bounded_rank_transport_candidate.py'):
        files['rank/' + name] = (HERE / name).read_bytes()
    files['teacher-storage-candidate-20261014/stream_archive.py'] = (
        HERE.parent / 'teacher-storage-candidate-20261014/stream_archive.py').read_bytes()
    for name in ('shared_storage_supervisor_candidate.py','shared_storage_lease_candidate.py'):
        files[name]=(HERE/name).read_bytes()
    files['qualification-contract.json'] = json.dumps({'resource_contract': {
        'CPU_affinity': [2], 'RAM_bytes': 2*1024**3, 'swap_bytes': 0, 'wall_seconds': 240},
        'scope': 'synthetic HTTPResponse socketpair to archive verification controls; no real archive or reference input'}).encode()
    pins = {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}
    files['source-pins.json'] = json.dumps(pins).encode()
    deploy = lifecycle.DEPLOY.replace(" assert '/' not in name",
        " rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts")
    deploy = deploy.replace(" assert hashlib.sha256(raw).hexdigest()==spec['sha256'];(r/name).write_bytes(raw)",
        " assert hashlib.sha256(raw).hexdigest()==spec['sha256']\n f=r/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(raw)")
    for label, code in [('job', JOB), ('harness', harness), ('deploy', deploy)]:
        compile(code, label, 'exec')
    value = {'root': '/home/lbin/rbf-shared-supervision-controls-20261019', 'files': {
        name: {'data': base64.b64encode(raw).decode(), 'sha256': hashlib.sha256(raw).hexdigest()}
        for name, raw in files.items()}}
    run = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        'lbin@10.100.35.112', 'python3 -u -c ' + shlex.quote(deploy)],
        input=json.dumps(value), capture_output=True, text=True, timeout=30)
    record = {'returncode': run.returncode, 'stdout': run.stdout, 'stderr': run.stderr,
              'source_pins': pins, 'real_inputs_mounted': False, 'scientific_acceptance': False}
    with receipt.open('x') as stream:
        json.dump(record, stream, indent=2)
    print(json.dumps(record))
    raise SystemExit(run.returncode)


if __name__ == '__main__':
    main()
