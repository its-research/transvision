"""Synthetic in-memory read amplification profile with an exact wall guard."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import launch_real_virtual_storage_ssh112 as original

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REMOTE = '/home/lbin/rbf-random-gzip-read-profile-controls-20261015'


def payload():
    prefix = original.JOB[:original.JOB.index('binding_raw=')]
    prefix = prefix.replace('p=json.load(sys.stdin)',
        "p=json.loads(pathlib.Path('/job/request.json').read_text())")
    prefix = prefix.replace('os.sched_getaffinity(0)=={0}', 'os.sched_getaffinity(0)=={2}')
    prefix = prefix.replace('(8*1024**3,8*1024**3)', '(64*1024**2,64*1024**2)')
    prefix = prefix.replace('signal.alarm(14400)', 'signal.alarm(240)')
    prefix = prefix.replace('from run_virtual_teacher_storage_qualification import qualify', '')
    job = prefix + """
sys.path.insert(0,str(root/'docs/recover-before-fuse/teacher-compact-storage-20261014'))
from profile_random_gzip_reads_candidate import profile
try:
 result=profile()
 result.update(source_pins=p['source_pins'],memory_peak_bytes=int((cg/'memory.peak').read_text()),
               CPU_affinity=[2],RAM_bytes=2*1024**3,swap_bytes=0,CUDA_disabled=True,
               network_disabled=True,status='completed')
 raw=json.dumps(result,indent=2,allow_nan=False).encode()
 assert len(raw)<1024**2
 (out/'profile.json').write_bytes(raw)
 terminal={'status':'completed','profile_sha256':hashlib.sha256(raw).hexdigest(),'scientific_acceptance':False}
except BaseException as exc:
 (out/'terminal.json').write_text(json.dumps({'status':'failed','error_type':type(exc).__name__,'error':str(exc),'scientific_acceptance':False}))
 raise
else:
 (out/'terminal.json').write_text(json.dumps(terminal))
"""
    compile(job, 'synthetic_random_read_profile', 'exec')
    paths = [HERE/name for name in ('profile_random_gzip_reads_candidate.py',
        'unbuffered_indexed_archive_candidate.py', 'indexed_archive_from_binding_candidate.py')]
    files = {str(path.relative_to(ROOT)): path.read_bytes() for path in paths}
    files['job.py'] = job.encode()
    pins = {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}
    guard = (HERE/'exact_container_wall_guard.py').read_bytes()
    qualified = json.loads((HERE/'exact-container-wall-guard-Linux-lifecycle-20261015.json').read_bytes())
    assert qualified['returncode'] == 0 and qualified['guard_sha256'] == hashlib.sha256(guard).hexdigest()
    contract = {'software_result_sha256': json.loads((HERE/'real-virtual-storage-contract-20261015.json').read_bytes())['software_result_sha256'],
        'resource_contract': {'CPU_affinity': [2], 'RAM_bytes': 2*1024**3, 'swap_bytes': 0,
                              'wall_seconds': 240},
        'scope': 'offline synthetic80MiB transport only; no real SQLite or experiment inputs'}
    return {'root': REMOTE, 'code_root': original.CODE_ROOT, 'source_pins': pins,
            'contract': contract, 'guard': base64.b64encode(guard).decode(),
            'guard_sha256': hashlib.sha256(guard).hexdigest(),
            'image': contract_image(),
            'files': {name: {'data': base64.b64encode(raw).decode(), 'sha256': pins[name]}
                      for name, raw in files.items()}}


def contract_image():
    return 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'


DEPLOY = r'''
from pathlib import Path
from datetime import datetime,timezone
import sys,json,base64,hashlib,subprocess,os,shutil
p=json.load(sys.stdin);r=Path(p['root']);assert not r.exists()
assert shutil.disk_usage(r.parent).free>32*1024**3
mem=dict(x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines());assert int(mem['MemAvailable'].split()[0])*1024>8*1024**3
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
 d=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0];cpus=d['HostConfig']['CpusetCpus'];assert cpus
 occupied=set()
 for section in cpus.split(','):
  bounds=list(map(int,section.split('-')));occupied.update(range(bounds[0],bounds[-1]+1))
 assert 2 not in occupied,'preserve existing CPU2 task'
r.mkdir();(r/'output').mkdir();(r/'guard-output').mkdir()
for name,spec in p['files'].items():
 rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
 raw=base64.b64decode(spec['data'],validate=True);assert hashlib.sha256(raw).hexdigest()==spec['sha256']
 f=r/rel;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(raw)
guard=base64.b64decode(p['guard'],validate=True);assert hashlib.sha256(guard).hexdigest()==p['guard_sha256'];(r/'guard.py').write_bytes(guard)
cr=json.dumps(p['contract'],indent=2).encode();(r/'qualification-contract.json').write_bytes(cr)
(r/'request.json').write_text(json.dumps({'source_pins':p['source_pins']}))
cmd=['docker','run','--detach','--pull=never','--name',r.name,'--user',str(os.getuid())+':'+str(os.getgid()),'--cpuset-cpus','2','--cpus','1','--memory','2g','--memory-swap','2g','--pids-limit','64','--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges','--env','CUDA_VISIBLE_DEVICES=','--env','NVIDIA_VISIBLE_DEVICES=void','--env','PYTHONDONTWRITEBYTECODE=1','--mount','type=bind,src='+str(r)+',dst=/job,readonly','--mount','type=bind,src='+str(r/'output')+',dst=/output','--mount','type=bind,src='+p['code_root']+',dst=/code,readonly','--entrypoint','python3',p['image'],'/job/job.py']
cid=subprocess.check_output(cmd,text=True).strip();info=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0]
guard_pid=None
if info['State']['Running']:
 policy={'kind':'rbf_exact_existing_container_wall_guard_v1','container_id':cid,'container_name':r.name,'image':p['image'],'started_at':info['State']['StartedAt'],'container_PID':info['State']['Pid'],'CPU':2,'job_root':str(r),'contract_name':'qualification-contract.json','contract_sha256':hashlib.sha256(cr).hexdigest(),'resource_key':'resource_contract','wall_seconds':240}
 (r/'policy.json').write_text(json.dumps(policy,indent=2))
 with (r/'guard.log').open('x') as log:
  process=subprocess.Popen([sys.executable,'-I','-u',str(r/'guard.py'),'--policy',str(r/'policy.json'),'--output',str(r/'guard-output')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);guard_pid=process.pid
record={'checked_at':datetime.now(timezone.utc).isoformat(),'root':str(r),'container_id':cid,'container_PID':info['State']['Pid'],'guard_PID':guard_pid,'source_pins':p['source_pins'],'guard_source_sha256':p['guard_sha256'],'resource_contract':p['contract']['resource_contract'],'scientific_acceptance':False,'real_inputs_mounted':False}
(r/'launch.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
'''


if __name__ == '__main__':
    out = HERE/'random-gzip-read-profile-linux-launch-20261015.json'
    assert not out.exists(), 'preserve prior control'
    compile(DEPLOY, 'deploy', 'exec')
    value = payload()
    run = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
        'lbin@10.100.35.112', 'python3 -u -c '+shlex.quote(DEPLOY)],
        input=json.dumps(value), capture_output=True, text=True, timeout=30)
    record = {'returncode': run.returncode, 'stdout': run.stdout, 'stderr': run.stderr,
              'source_pins': value['source_pins'], 'real_inputs_mounted': False,
              'scientific_acceptance': False}
    with out.open('x') as stream:
        json.dump(record, stream, indent=2)
    print(json.dumps(record))
    if run.returncode:
        raise SystemExit(run.returncode)
