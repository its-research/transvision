"""One bounded CPU probe of original teacher source paths; no dataset execution."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
ORIGINAL = Path('/Volumes/Data/test/recover-before-fuse')
REMOTE = '/home/lbin/rbf-teacher-oracle-container-probe-20261015'
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
PROBE = r'''
import os,sys,signal,json,hashlib,importlib.util,glob
from pathlib import Path
signal.alarm(45)
root=Path('/Volumes/Data/test/recover-before-fuse')
manifest=json.loads((root/'probe-manifest.json').read_bytes())
for name,spec in manifest['files'].items():
 data=(root/name).read_bytes()
 assert len(data)==spec['bytes'] and hashlib.sha256(data).hexdigest()==spec['sha256']
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['NVIDIA_VISIBLE_DEVICES']=='void'
assert not glob.glob('/dev/nvidia*')
cg=Path('/sys/fs/cgroup')
assert (cg/'memory.max').read_text().strip()==str(2*1024**3)
assert (cg/'memory.swap.max').read_text().strip()=='0'
quota,period=map(int,(cg/'cpu.max').read_text().split());assert quota==period
assert sorted(os.sched_getaffinity(0))==[1]
assert (cg/'pids.max').read_text().strip()=='64'
folder=root/'source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005'
sys.path.insert(0,str(folder))
s=importlib.util.spec_from_file_location('frozen_teacher_probe_acceptor',folder/'accept_final_refit_capacity_teacher.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
driver,refs=a.modules()
assert sorted(refs)==manifest['oracle_keys']
assert refs['fresh'].ATOL==refs['fresh'].RTOL==refs['cache203'].ATOL==refs['cache203'].RTOL==1e-8
assert 'torch' not in sys.modules
import numpy
for name,spec in manifest['files'].items():
 assert hashlib.sha256((root/name).read_bytes()).hexdigest()==spec['sha256']
print(json.dumps({'status':'passed','source_files':len(manifest['files']),
 'original_absolute_source_paths_preserved':True,'all_source_SHA_readback':True,
 'oracle_keys':sorted(refs),'numpy_version':numpy.__version__,'python':sys.version,
 'CPU_affinity':sorted(os.sched_getaffinity(0)),'cpu_max':(cg/'cpu.max').read_text().strip(),
 'memory_max':(cg/'memory.max').read_text().strip(),'memory_swap_max':(cg/'memory.swap.max').read_text().strip(),
 'GPU_devices':glob.glob('/dev/nvidia*'),'torch_imported':False,'teacher_SQLite_read':False,
 'cache_admission_constructed':False,'full_target_memory_qualified':False,'scientific_acceptance':False}))
'''
DEPLOY = r'''
import sys,json,hashlib,subprocess,shutil,os
from pathlib import Path
p=json.load(sys.stdin);root=Path(p['root'])
assert root==Path('/home/lbin/rbf-teacher-oracle-container-probe-20261015')
assert not root.exists() and not root.is_symlink()
assert shutil.disk_usage(root.parent).free>16*1024**3
mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()}
assert mem['MemAvailable']>4*1024**3
assert 1 in os.sched_getaffinity(0)
assert sum(len(x['source'].encode()) for x in p['files'].values())<2*1024**2
root.mkdir()
for name,spec in p['files'].items():
 rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
 data=spec['source'].encode();assert hashlib.sha256(data).hexdigest()==spec['sha256']
 target=root/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
(root/'probe-manifest.json').write_text(json.dumps(p['manifest']))
cmd=['docker','run','--rm','--pull=never','--name','rbf-teacher-oracle-path-probe-20261015',
 '--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges',
 '--user=1000:1000','--cpus=1','--cpuset-cpus=1','--memory=2g','--memory-swap=2g','--pids-limit=64',
 '--tmpfs=/tmp:rw,nosuid,nodev,size=64m','--workdir=/tmp',
 '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void',
 '-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-e','PYTHONDONTWRITEBYTECODE=1',
 '--mount','type=bind,src='+str(root)+',dst=/Volumes/Data/test/recover-before-fuse,readonly',
 '--entrypoint=/usr/bin/python3.12',p['image'],'-B','-c',p['probe']]
r=subprocess.run(cmd,text=True,capture_output=True,timeout=60)
record={'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr,
 'image':p['image'],'remote_root':str(root),'free_before':shutil.disk_usage(root.parent).free,
 'available_memory_before':mem['MemAvailable'],'collector_cpu0_preserved':True,
 'probe_CPU':1,'probe_RAM_bytes':2*1024**3,'probe_swap_bytes':0,
 'probe_wall_alarm_seconds':45,'source_bytes':sum(len(x['source'].encode()) for x in p['files'].values()),
 'scientific_acceptance':False}
(root/'result.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record),flush=True)
sys.exit(r.returncode)
'''


def main():
    out = HERE/'original-oracle-container-probe-result.json'
    if out.exists(): raise FileExistsError('prior probe result preserved')
    manifest = json.loads((HERE/'original-oracle-container-probe-files.json').read_bytes())
    files = {}
    for name, spec in manifest['files'].items():
        data = (ORIGINAL/name).read_bytes()
        if len(data)!=spec['bytes'] or hashlib.sha256(data).hexdigest()!=spec['sha256']:
            raise ValueError('original source changed')
        files[name] = dict(spec,source=data.decode())
    payload = dict(root=REMOTE,image=IMAGE,files=files,manifest=manifest,probe=PROBE)
    result = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -c '+shlex.quote(DEPLOY)],
        input=json.dumps(payload),text=True,capture_output=True,timeout=80)
    record = dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,
                  launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with out.open('x') as stream: json.dump(record,stream,indent=2)
    print(json.dumps(record),flush=True)
    if result.returncode: raise SystemExit(result.returncode)


if __name__=='__main__': main()
