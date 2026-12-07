"""Fresh sealed-byte hash plus original small-receipt gates after natural exit.

No experiment retry, source archive download or artifact export. The remote
hasher claims one otherwise unclaimed CPU, disables CUDA and has an independent
60-second parent deadline. It reads at most the original 8-GiB sealed-file cap.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import readback_dependency_fixed_storage as original


HASHER = r'''
import hashlib,json,os,pathlib,resource,stat,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['NVIDIA_VISIBLE_DEVICES']='void'
os.sched_setaffinity(0,{1})
resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
resource.setrlimit(resource.RLIMIT_CPU,(55,55))
p=json.load(sys.stdin);f=pathlib.Path(p['path']);before=f.stat(follow_symlinks=False)
assert stat.S_ISREG(before.st_mode) and 0<before.st_size<=8*1024**3
h=hashlib.sha256();total=0
with f.open('rb',buffering=0) as stream:
 opened=os.fstat(stream.fileno())
 assert (opened.st_dev,opened.st_ino,opened.st_size)==(before.st_dev,before.st_ino,before.st_size)
 while True:
  chunk=stream.read(1024**2)
  if not chunk:break
  total+=len(chunk);assert total<=before.st_size;h.update(chunk)
 after=os.fstat(stream.fileno())
end=f.stat(follow_symlinks=False)
identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
assert identity(before)==identity(opened)==identity(after)==identity(end)
assert total==before.st_size
print(json.dumps({'sha256':h.hexdigest(),'bytes':total,'stable_file_identity':True,
 'CPU_affinity':list(os.sched_getaffinity(0)),'RAM_address_space_bytes':2*1024**3,
 'CUDA_disabled':os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['NVIDIA_VISIBLE_DEVICES']=='void',
 'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
'''


def validate_fresh_hash(bundle, summary):
    value = bundle['fresh_sealed_SHA_readback']
    assert value['sha256'] == summary['sealed_sha256_from_full_in_job_readback']
    assert value['bytes'] == summary['sealed_file_bytes']
    assert value['stable_file_identity'] is True
    assert value['CPU_affinity'] == [1]
    assert value['RAM_address_space_bytes'] == 2*1024**3
    assert value['CUDA_disabled'] is True
    assert value['peak_RSS_KiB'] * 1024 <= 2*1024**3


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists(), 'preserve previous readback'
    contract, member = original.metadata()
    # The original query first requires the exact container to have stopped and
    # the original supervisor to be absent. Only then may hashing begin.
    remote = original.REMOTE.replace("print(json.dumps({'root':", "bundle={'root':")
    tail = "'files':files,'sealed_file_ordinary':ordinary,'sealed_file_bytes':sealed.stat().st_size}))"
    replacement = "'files':files,'sealed_file_ordinary':ordinary,'sealed_file_bytes':sealed.stat().st_size}\n"
    assert remote.count(tail) == 1
    remote = remote.replace(tail, replacement)
    remote += r'''
import os,shutil
assert info['State']['ExitCode']==0 and info['State']['OOMKilled'] is False
assert shutil.disk_usage(r).free>=8*1024**3
mem=dict(x.split(':',1) for x in pathlib.Path('/proc/meminfo').read_text().splitlines())
assert int(mem['MemAvailable'].split()[0])*1024>=2*1024**3
for active in subprocess.check_output(['docker','ps','-q'],text=True).split():
 d=json.loads(subprocess.check_output(['docker','inspect',active],text=True))[0]
 cpus=d['HostConfig']['CpusetCpus'];assert cpus,'unqualified unpinned container present'
 for section in cpus.split(','):
  bounds=list(map(int,section.split('-')))
  assert 1 not in range(bounds[0],bounds[-1]+1),'CPU1 belongs to a live container'
child=subprocess.run([sys.executable,'-c',p['hasher']],
 input=json.dumps({'path':str(sealed)}),capture_output=True,text=True,timeout=60,
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='void'))
child.check_returncode();bundle['fresh_sealed_SHA_readback']=json.loads(child.stdout)
print(json.dumps(bundle))
'''
    compile(remote, 'terminal_readback_with_fresh_hash', 'exec')
    request = {'root': original.entry.REMOTE, 'container_id': original.CONTAINER,
        'files': original.FILES, 'hasher': HASHER}
    run = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],
        input=json.dumps(request),capture_output=True,text=True,timeout=80)
    run.check_returncode()
    bundle = original.strict_json(run.stdout)
    summary = original.validate(bundle, contract, member)
    summary['sealed_file_bytes'] = bundle['sealed_file_bytes']
    validate_fresh_hash(bundle, summary)
    args.output.mkdir()
    for name, spec in bundle['files'].items():
        path=args.output/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(spec['text'].encode('utf-8'))
    summary.update(sealed_file_full_SHA_recomputed_by_this_readback=True,
        fresh_sealed_SHA_readback=bundle['fresh_sealed_SHA_readback'])
    (args.output/'readback-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))
