"""Launch once only after full original input transfer and live capacity gates."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
REMOTE = '/home/lbin/rbf-teacher-sequence0010-cached-numeric-20261015'
DEPLOY = r'''
import os,sys,json,hashlib,fcntl,shutil,subprocess,time
from pathlib import Path
p=json.load(sys.stdin)
root=Path('/home/lbin/rbf-teacher-sequence0010-cached-numeric-20261015')
assert p['root']==str(root) and not root.exists() and not root.is_symlink()
assert p['retry_authorization']['approved_retry'] is True
assert p['retry_authorization']['contract_sha256']==p['contract_sha']
assert p['retry_authorization']['launcher_sha256']==p['launcher_sha256']
prior=Path('/home/lbin/rbf-teacher-sequence0010-numeric-20261015')
assert not Path('/proc/932801').exists(),'failed original numeric supervisor still present'
assert json.loads((prior/'supervisor-terminal.json').read_bytes())['returncode']==1
failure=json.loads((prior/'output/verification/failure.json').read_bytes())
assert failure['error_type']=='TimeoutError' and failure['elapsed_seconds']>=14400
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
 item=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0]
 cpus=item['HostConfig']['CpusetCpus'];assert cpus,'active container has unbounded CPU affinity'
 occupied=set()
 for section in cpus.split(','):
  ends=list(map(int,section.split('-')));occupied.update(range(ends[0],ends[-1]+1))
 assert 1 not in occupied,'CPU1 occupied; preserve existing tasks'

inputs=Path('/home/lbin/rbf-teacher-seed1337-inputs-bounded-20261015')
assert inputs.is_dir() and not inputs.is_symlink(),'complete input directory absent; do not launch'
proof=json.loads((inputs/'transfer-result.json').read_bytes())
assert proof['status']=='completed' and proof['full_input_transfer_verified'] is True
assert proof['verified_files']==32692
assert hashlib.sha256((inputs/'input-manifest.json').read_bytes()).hexdigest()==p['input_sha']==proof['manifest_sha256']
lock=(inputs/'receiver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()}
assert mem['MemAvailable']>8*1024**3
collector=Path('/home/lbin/rbf-teacher-rank6-compact-20261015')
used=sum(x.stat().st_blocks*512 for x in collector.rglob('*') if x.is_file())
collector_finished=(collector/'terminal.json').is_file() and json.loads((collector/'terminal.json').read_bytes()).get('status')=='completed' and not Path('/proc/922401').exists()
remaining_collector_reserve=0 if collector_finished else max(0,48*1024**3-used)
# Once collection has sealed, reserve the separate CPU0 readback's full
# admitted scratch too. Existing allocations are already reflected by df.
rank_readback_reserve=8*1024**3 if collector_finished else 0
free=shutil.disk_usage(root.parent).free
assert free>16*1024**3+2*1024**3+8*1024**3+6*1024**3,'shared live-storage/numeric scratch reserve insufficient'
assert 1 in os.sched_getaffinity(0) and os.getuid()==1000
image=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',p['image']],text=True).strip()
assert image==p['image']
name='rbf-teacher-sequence0010-cached-numeric-20261015'
names=subprocess.check_output(['docker','ps','-a','--format','{{.Names}}'],text=True).splitlines()
assert name not in names,'prior numeric container preserved'
source=Path('/home/lbin/rbf-teacher-oracle-container-probe-20261015')
sample=Path('/home/lbin/rbf-storage-qualification-20261015')
assert source.is_dir() and sample.is_dir() and not source.is_symlink() and not sample.is_symlink()
assert sum(len(x['text'].encode()) for x in p['files'].values())<2*1024**2
root.mkdir();(root/'runtime').mkdir();(root/'output').mkdir()
# Mountpoints must exist before mounting the parent namespace read-only.
# Hardlinks preserve the small qualified source bytes without changing them.
namespace=root/'namespace';namespace.mkdir()
shutil.copytree(source/'source-freezes',namespace/'source-freezes',copy_function=os.link)
(namespace/'artifacts').mkdir();(namespace/'receipts').mkdir()
for name,spec in p['files'].items():
 rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
 data=spec['text'].encode();assert hashlib.sha256(data).hexdigest()==spec['sha256']
 target=root/rel;target.parent.mkdir(exist_ok=True,parents=True)
 with target.open('xb') as f:f.write(data)
cmd=['docker','run','--rm','--pull=never','--name','rbf-teacher-sequence0010-cached-numeric-20261015',
 '--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges',
 '--user=1000:1000','--cpus=1','--cpuset-cpus=1','--memory=2g','--memory-swap=2g','--pids-limit=64',
 '--tmpfs=/tmp:rw,nosuid,nodev,size=64m','--workdir=/tmp',
 '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void',
 '-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-e','PYTHONDONTWRITEBYTECODE=1']
R='/Volumes/Data/test/recover-before-fuse'
for src,dst,readonly in [(namespace,R,True),(inputs/'artifacts',R+'/artifacts',True),
 (inputs/'receipts',R+'/receipts',True),(inputs,'/inputs',True),(sample,'/sample',True),
 (root,'/job',True),(root/'runtime','/runtime',True),(root/'output','/output',False)]:
 cmd+=['--mount','type=bind,src='+str(src)+',dst='+dst+(',readonly' if readonly else '')]
cmd+=['--entrypoint=/usr/bin/python3.12',p['image'],'-B','/job/run_sequence0010_cached_numeric_candidate.py',
 '--contract','/job/sequence0010-cached-numeric-candidate-contract-20261015.json','--contract-sha256',p['contract_sha'],
 '--output','/output/verification']
admission={'checked_at':time.time(),'free_bytes':free,'MemAvailable':mem['MemAvailable'],
 'collector_current_bytes':used,'collector_reserved_max_bytes':48*1024**3,
 'collector_completed_and_PID_absent':collector_finished,'collector_remaining_reserved_bytes':remaining_collector_reserve,
 'rank_readback_reserved_scratch_bytes':rank_readback_reserve,
 'numeric_scratch_max_bytes':2*1024**3,'free_reserve_bytes':8*1024**3,
 'CPU_affinity':[1],'RAM_bytes':2*1024**3,'swap_bytes':0,'CUDA_disabled':True,
 'image':image,'contract_sha256':p['contract_sha'],'scientific_acceptance':False}
(root/'launch-admission.json').write_text(json.dumps(admission,indent=2))
pid=os.fork()
if pid:
 (root/'supervisor.json').write_text(json.dumps({'pid':pid,'root':str(root),'stage':'forked'}))
 print(json.dumps({'pid':pid,'root':str(root),'stage':'forked','scientific_acceptance':False}),flush=True)
 sys.exit(0)
os.setsid();os.nice(10)
null=os.open('/dev/null',os.O_RDONLY);os.dup2(null,0);os.close(null)
fd=os.open(str(root/'supervisor.log'),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
os.dup2(fd,1);os.dup2(fd,2);os.close(fd)
try:
 with (root/'progress.log').open('x') as log:
  r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
 record={'returncode':r.returncode,'container_name':'rbf-teacher-sequence0010-cached-numeric-20261015',
  'contract_sha256':p['contract_sha'],'scientific_acceptance':False,'ended_at':time.time()}
 (root/'supervisor-terminal.json').write_text(json.dumps(record,indent=2))
finally:os._exit(0)
'''


def payload():
    contract_file = HERE / 'sequence0010-cached-numeric-candidate-contract-20261015.json'
    raw = contract_file.read_bytes()
    contract = json.loads(raw)
    paths = {contract_file.name: contract_file}
    paths[contract['runner']['name']] = HERE / contract['runner']['name']
    expected = {contract['runner']['name']: contract['runner']['sha256']}
    for spec in contract['metadata'].values():
        paths[spec['name']] = HERE / spec['name']
        expected[spec['name']] = spec['sha256']
    for name, spec in contract['reader_sources'].items():
        paths['runtime/' + name] = Path(__file__).resolve().parents[3] / 'tools/event_track_v2x' / name
        expected['runtime/' + name] = spec['sha256']
    files = {}
    for name, path in paths.items():
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if name in expected:
            assert digest == expected[name], 'prepared source changed: ' + name
        files[name] = {'text': data.decode(), 'sha256': digest}
    return {'root': REMOTE, 'image': IMAGE, 'files': files,
            'input_sha': contract['input_manifest_sha256'],
            'contract_sha': hashlib.sha256(raw).hexdigest()}


_prepared_payload=payload

def payload():
    approval_file=HERE/'sequence0010-cached-numeric-retry-authorization-20261015.json'
    if not approval_file.is_file():
        raise PermissionError('explicit user approval for this failed numeric retry is pending')
    authorization=json.loads(approval_file.read_bytes())
    assert authorization['approved_retry'] is True and authorization['user_reply'].strip()
    result=_prepared_payload()
    current=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert authorization['launcher_sha256']==current
    assert authorization['contract_sha256']==result['contract_sha']
    result.update(retry_authorization=authorization,launcher_sha256=current)
    return result


if __name__ == '__main__':
    out = HERE / 'sequence0010-cached-numeric-launch-20261015.json'
    assert not out.exists(), 'prior launch record preserved'
    p = payload()
    r = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112',
                        'python3 -c ' + shlex.quote(DEPLOY)],
                       input=json.dumps(p), text=True, capture_output=True, timeout=90)
    result = {'returncode': r.returncode, 'stdout': r.stdout, 'stderr': r.stderr,
              'contract_sha256': p['contract_sha'], 'remote_root': REMOTE,
              'scientific_acceptance': False}
    with out.open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result), flush=True)
    if r.returncode:
        raise SystemExit(r.returncode)
