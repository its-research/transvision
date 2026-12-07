"""Source-stable factor retry preparation/launch; explicit new retry grant required."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import shlex
import subprocess

P = Path(__file__).resolve().parent
PREP = P/'original-four-raw-factor-first-pass-preparation-20261028'
ROOT = '/home/lbin/rbf-original1337-four-raw-factor-source-stable-20261028'
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
SCOPE = 'original1337_four_raw_factor_source_stable_once'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


REMOTE = r'''
from pathlib import Path
import json,sys,hashlib,subprocess,shutil,os,time
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-original1337-four-raw-factor-source-stable-20261028')
assert not root.exists() and not root.is_symlink()
assert root.name not in subprocess.check_output(['docker','ps','-a','--format','{{.Names}}'],text=True).splitlines()
mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()}
assert mem['MemAvailable']>8*1024**3 and shutil.disk_usage(root.parent).free>8*1024**3+2*1024**2
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
assert subprocess.check_output(['docker','image','inspect',image,'--format','{{.Id}}'],text=True).strip()==image
for name,spec in p['files'].items():
 assert Path(name).name==name and hashlib.sha256(spec['text'].encode()).hexdigest()==spec['sha256']
c=json.loads(p['files']['contract.json']['text'])
assert p['files']['contract.json']['sha256']==p['contract_SHA']
assert c['frozen_factor_function_source_SHA']=='349423d30e6cff74efc13e0e3b1838e544d9f677193b176b0e437f126774c740'
reference=Path('/home/lbin/rbf-teacher-final-model-reference-20261028')
for name,pin in c['reference_receipts'].items():assert hashlib.sha256((reference/name).read_bytes()).hexdigest()==pin
for case in c['cases']:
 for member in case['members']:
  path=Path(case['raw_source_root'])/Path(member['name']).name
  assert path.is_file() and not any(x.is_symlink() for x in (path,*path.parents)) and path.stat().st_size==member['bytes']
proof={'at':time.time(),'MemAvailable':mem['MemAvailable'],'disk_free':shutil.disk_usage(root.parent).free,
 'CPU_affinity_observed':sorted(os.sched_getaffinity(0)),'new_CPU_RAM_affinity_BLAS_CUDA_caps':False,
 'existing_original_sources_preserved':True,'teacher_target_oracles_reexecuted':False,'automatic_retry':False}
if p['preflight_only']:
 proof.update(numerical_execution=False,container_created=False,authorization_still_required=True)
 print(json.dumps(proof));raise SystemExit(0)
auth=p['authorization']
assert auth['approved'] and auth['direct_human_reply_received'] and auth['execution_count']==1
assert auth['scope']=='original1337_four_raw_factor_source_stable_once'
assert auth['entry_sha256']==p['files']['runner.py']['sha256'] and auth['contract_sha256']==p['contract_SHA']
root.mkdir();(root/'output').mkdir()
for name,spec in p['files'].items():
 with (root/name).open('x') as stream:stream.write(spec['text'])
 assert hashlib.sha256((root/name).read_bytes()).hexdigest()==spec['sha256']
with (root/'human-authorization.json').open('x') as stream:json.dump(auth,stream,indent=2)
cmd=['docker','run','--detach','--name',root.name,'--restart=no','--pull=never','--gpus','all',
 '--network','none','--user','1000:1000','--env','PYTHONDONTWRITEBYTECODE=1',
 '--mount','type=bind,src='+str(root)+',dst=/job,readonly',
 '--mount','type=bind,src='+str(root/'output')+',dst=/output',
 '--mount','type=bind,src='+str(reference)+',dst=/reference,readonly']
for case in c['cases']:
 cmd+=['--mount','type=bind,src='+case['raw_source_root']+',dst=/source/'+case['sequence']+',readonly']
cmd+=['--entrypoint','/usr/bin/python3.12',image,'-B','/job/runner.py',
 '--contract','/job/contract.json','--contract-sha256',p['contract_SHA']]
proof.update(command=cmd,authorization_sha256=hashlib.sha256((root/'human-authorization.json').read_bytes()).hexdigest())
(root/'launch-admission.json').write_text(json.dumps(proof,indent=2))
try:
 result=subprocess.run(cmd,capture_output=True,text=True,timeout=60)
 proof.update(docker_returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
 assert result.returncode==0,result.stderr
 identifier=result.stdout.strip();assert len(identifier)==64 and all(x in '0123456789abcdef' for x in identifier)
 proof['container_ID']=identifier
finally:(root/'launch-observation.json').write_text(json.dumps(proof,indent=2))
print(json.dumps(proof))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--authorization', type=Path)
    a = ap.parse_args()
    assert not __import__('sys').flags.optimize
    assert a.output.is_absolute() and a.output.is_relative_to('/Volumes/Data/test/recover-before-fuse')
    assert not any(x.is_symlink() for x in (a.output, *a.output.parents))
    repair = json.loads((PREP/'source-stable-repair-preparation.json').read_bytes())
    controls = json.loads((PREP/'actual-qualified-container-cross-version-source-control.json').read_bytes())
    assert controls['actual_container_software_control_exit_code'] == 0
    assert controls['source_function_bytes_cross_runtime_equal'] and len(controls['checks']) == 6
    assert controls['function_source_SHA'] == repair['frozen_function_source_SHA']
    runner = Path(repair['new_runner'])
    contract = Path(repair['new_contract'])
    assert sha(runner) == repair['new_runner_SHA'] and sha(contract) == repair['new_contract_SHA']
    frozen = Path('/Volumes/Data/test/recover-before-fuse/source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005/collect_final_refit_capacity_teacher.py')
    assert sha(frozen) == repair['frozen_whole_source_SHA']
    files = {'runner.py': runner, 'frozen-factor-collector.py': frozen, 'contract.json': contract}
    payload = dict(files={name: dict(text=path.read_text(), sha256=sha(path)) for name,path in files.items()},
                   contract_SHA=sha(contract), preflight_only=a.authorization is None)
    if a.authorization is not None:
        auth = json.loads(a.authorization.read_bytes())
        assert auth['approved'] and auth['direct_human_reply_received'] and auth['execution_count'] == 1
        assert auth['scope'] == SCOPE and auth['entry_sha256'] == sha(runner) and auth['contract_sha256'] == sha(contract)
        save(PREP/'source-stable-execution-request.json', dict(
            at=datetime.datetime.now().astimezone().isoformat(), authorization_sha256=sha(a.authorization),
            launcher_SHA=sha(__file__), entry_SHA=sha(runner), contract_SHA=sha(contract),
            remote_root=ROOT, unknown_outcome_requires_same_container_inspection=True,
            automatic_retry=False))
        payload['authorization'] = auth
    result = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)], input=json.dumps(payload),
        capture_output=True, text=True)
    record = dict(at=datetime.datetime.now().astimezone().isoformat(),
        actual_SSH_exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr,
        numerical_launch_requested=a.authorization is not None, automatic_retry=False)
    save(a.output, record)
    assert result.returncode == 0, result.stderr
    print(result.stdout)


if __name__ == '__main__':
    main()
