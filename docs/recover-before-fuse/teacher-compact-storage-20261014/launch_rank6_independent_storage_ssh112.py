"""Launch storage-only readback after completed collection, without retrying it."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
REMOTE = '/home/lbin/rbf-teacher-rank6-independent-storage-20261015'
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
INVENTORY_SHA = '19be205293913ed3b7a84212f33cf9807d1fa4a669dac3f328806247b640d4c4'
INSPECT = r'''
import json,hashlib
from pathlib import Path
root=Path('/home/lbin/rbf-teacher-rank6-compact-20261015')
terminal=json.loads((root/'terminal.json').read_bytes())
assert terminal['status']=='completed','collection is not completed; preserve current process'
assert not Path('/proc/922401').exists(),'collector PID still present; do not overlap CPU0'
manifest=root/'collected/compact-storage.json'
proof=json.loads(manifest.read_bytes())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
reference=Path('/home/lbin/rbf-teacher-final-model-reference-20261015')
ref_terminal=json.loads((reference/'terminal.json').read_bytes())
assert ref_terminal['status']=='completed' and ref_terminal['verified_files']==4
assert ref_terminal['verified_bytes']==93178447
assert digest(reference/'reference-manifest.json')==ref_terminal['manifest_sha256']
receipts={}
for x in proof['files']:
 if 'storage_receipt' in x:
  p=Path(x['storage_receipt']);assert not p.is_absolute() and '..' not in p.parts
  target=root/'collected'/p
  assert not any(x.is_symlink() for x in (target,*target.parents))
  receipts[str(p)]=digest(target)
print(json.dumps({'terminal_sha256':digest(root/'terminal.json'),
 'reference_manifest_sha256':ref_terminal['manifest_sha256'],
 'reference_terminal_sha256':digest(reference/'terminal.json'),
 'manifest_sha256':digest(manifest),'storage_receipts':receipts,
 'archive_sha256':proof['archive_sha256'],'archive_bytes':proof['archive_bytes']}))
'''
DEPLOY = r'''
import os,sys,json,hashlib,shutil,subprocess,time
from pathlib import Path
p=json.load(sys.stdin);root=Path(p['root'])
assert str(root)=='/home/lbin/rbf-teacher-rank6-independent-storage-20261015'
assert not root.exists() and not root.is_symlink(),'prior readback preserved'
collection=Path('/home/lbin/rbf-teacher-rank6-compact-20261015')
assert not Path('/proc/922401').exists(),'collector still present'
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
c=p['contract']
reference=Path('/home/lbin/rbf-teacher-final-model-reference-20261015')
assert digest(reference/'terminal.json')==c['reference_terminal_sha256']
assert digest(reference/'reference-manifest.json')==c['reference_manifest_sha256']
assert json.loads((reference/'terminal.json').read_bytes())['status']=='completed'
assert digest(collection/'terminal.json')==c['terminal_sha256']
assert json.loads((collection/'terminal.json').read_bytes())['status']=='completed'
assert digest(collection/'collected/compact-storage.json')==c['manifest_sha256']
for name,value in c['storage_receipts'].items():
 rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
 assert digest(collection/'collected'/rel)==value
mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()}
assert mem['MemAvailable']>4*1024**3
# Include the existing input transport's entire remaining 4 GiB allocation.
# No new archive cache or collection run is admitted here.
free=shutil.disk_usage(root.parent).free
assert free>8*1024**3+8*1024**3+4*1024**3+2*1024**3
assert 0 in os.sched_getaffinity(0) and os.getuid()==1000
assert subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',p['image']],text=True).strip()==p['image']
name=root.name
assert name not in subprocess.check_output(['docker','ps','-a','--format','{{.Names}}'],text=True).splitlines()
assert sum(len(x['text'].encode()) for x in p['files'].values())<1024**2
root.mkdir();(root/'output').mkdir()
for name,spec in p['files'].items():
 assert Path(name).name==name
 data=spec['text'].encode();assert hashlib.sha256(data).hexdigest()==spec['sha256']
 with (root/name).open('xb') as f:f.write(data)
raw=json.dumps(c,sort_keys=True,indent=2).encode()
with (root/'contract.json').open('xb') as f:f.write(raw)
contract_sha=hashlib.sha256(raw).hexdigest()
cmd=['docker','run','--rm','--pull=never','--name',root.name,'--network=none','--read-only',
 '--cap-drop=ALL','--security-opt=no-new-privileges','--user=1000:1000',
 '--cpus=1','--cpuset-cpus=0','--memory=2g','--memory-swap=2g','--pids-limit=64',
 '--tmpfs=/tmp:rw,nosuid,nodev,size=64m','--workdir=/tmp',
 '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','PYTHONDONTWRITEBYTECODE=1']
for source,target,ro in [(collection,'/collection',True),(reference,'/reference',True),(root,'/job',True),(root/'output','/output',False)]:
 cmd+=['--mount','type=bind,src='+str(source)+',dst='+target+(',readonly' if ro else '')]
cmd+=['--entrypoint=/usr/bin/python3.12',p['image'],'-B','/job/run_rank6_independent_storage.py',
 '--contract-sha256',contract_sha]
(root/'launch-admission.json').write_text(json.dumps({'at':time.time(),'free_bytes':free,
 'MemAvailable':mem['MemAvailable'],'CPU_affinity':[0],'RAM_bytes':2*1024**3,'swap_bytes':0,
 'scratch_bytes':8*1024**3,'reserve_bytes':8*1024**3,'input_allocation_reserved_bytes':4*1024**3,
 'sequence_numeric_reserved_scratch_bytes':2*1024**3,
 'wall_seconds':14400,'CUDA_disabled':True,'contract_sha256':contract_sha,'scientific_acceptance':False},indent=2))
pid=os.fork()
if pid:
 (root/'supervisor.json').write_text(json.dumps({'pid':pid,'root':str(root)}))
 print(json.dumps({'pid':pid,'root':str(root),'contract_sha256':contract_sha,'stage':'forked'}),flush=True)
 os._exit(0)
os.setsid();os.nice(10)
fd=os.open('/dev/null',os.O_RDONLY);os.dup2(fd,0);os.close(fd)
fd=os.open(root/'supervisor.log',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
os.dup2(fd,1);os.dup2(fd,2);os.close(fd)
with (root/'progress.log').open('x') as log:
 result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
(root/'supervisor-terminal.json').write_text(json.dumps({'returncode':result.returncode,
 'finished_at':time.time(),'scientific_acceptance':False,'contract_sha256':contract_sha}))
os._exit(0)
'''


def payload(observed):
    inventory_path = HERE/'rank6-original-member-inventory.json'
    raw = inventory_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == INVENTORY_SHA
    inventory = json.loads(raw)
    assert observed['archive_bytes'] == inventory['archive_bytes']
    assert observed['archive_sha256'] == inventory['archive_sha256']
    assert len(observed['storage_receipts']) == 5
    paths = {'run_rank6_independent_storage.py': HERE/'run_rank6_independent_storage.py',
             'inventory.json': inventory_path,
             'runtime-source-binding.json': HERE/'original-runtime-source-binding.json',
             'frozen-factor-collector.py': Path('/Volumes/Data/test/recover-before-fuse/source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005/collect_final_refit_capacity_teacher.py')}
    for name in ['verify_compact_teacher_collection.py', 'compact_teacher_reader.py',
                 'verify_compact_teacher_native_rows.py']:
        paths[name] = REPO/'tools/event_track_v2x'/name
    files = {name: {'text': path.read_text(), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
             for name, path in paths.items()}
    coverage_raw = (HERE/'teacher1337-full-cohort-coverage-contract.json').read_bytes()
    assert hashlib.sha256(coverage_raw).hexdigest() == '276f8179f5a0dbff39a791f3563eb0a2a0a82575581aed8bcbac0505ec799e84'
    coverage = json.loads(coverage_raw)
    events_raw = Path(coverage['original_events_file']).read_bytes()
    assert hashlib.sha256(events_raw).hexdigest() == coverage['original_events_sha256']
    envelope = json.loads(events_raw)
    all_events = envelope['events']
    assert len(all_events) == coverage['required_events'] == 7445
    groups = {}
    for sequence in coverage['ranks'][6]['expected_sequences']:
        sid = sequence['sequence_id']
        group = [e for e in all_events if e['sequence_id'] == sid]
        encoded = json.dumps(group,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        assert len(group) == sequence['events']
        assert hashlib.sha256(encoded).hexdigest() == sequence['events_sha256']
        groups[sid] = group
    grouped_raw = json.dumps(groups,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    origins_raw = json.dumps({s:envelope['origin_us_by_sequence'][s] for s in groups},sort_keys=True).encode()
    receipt = json.loads((HERE.parent/'teacher-authorized-restart-20261011/metadata-readback-20261014/receipt.json').read_bytes())
    registered = dict(receipt['plan'])
    assert registered.pop('cache_relative_root') == 'cache/cache-v2'
    plan_raw = json.dumps(registered,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    assert hashlib.sha256(plan_raw).hexdigest() == coverage['recipe_sha256']
    index_raw = Path('/Volumes/Data/test/recover-before-fuse/receipts/rbf-final-refit-three-seed-all-row-full-independent-numeric-acceptance-20261004.json').read_bytes()
    assert hashlib.sha256(index_raw).hexdigest() == registered['numeric_reference_admission_sha256']
    index_entry = next(x for x in json.loads(index_raw)['seeds'] if x['seed']==1337)
    byte_raw = Path(index_entry['prediction_byte_proof']).read_bytes()
    assert hashlib.sha256(byte_raw).hexdigest() == index_entry['prediction_byte_proof_sha256']
    reference_raw = json.dumps(json.loads((HERE/'final-model-reference-preflight.json').read_bytes()),
                               sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n'
    assert hashlib.sha256(reference_raw).hexdigest() == observed['reference_manifest_sha256']
    for name,data in [('coverage.json',coverage_raw),('registered-plan.json',plan_raw),
                      ('rank6-original-events.json',grouped_raw),('rank6-origins.json',origins_raw),
                      ('numeric-index.json',index_raw),('forward-byte-proof.json',byte_raw)]:
        files[name] = {'text':data.decode(),'sha256':hashlib.sha256(data).hexdigest()}
    expected = {
        'frozen-factor-collector.py': '6186a90746ee0439a7a4815fa0747fc7b322b607b8bc9bd990045fb542f0ec98',
        'runtime-source-binding.json': '2138b7bcc1146dbb11cdbd9965f9de14c528747d47eece15436bce11a096df88',
        'verify_compact_teacher_collection.py': 'ed4df7fc528e46406cbcb3f25a1fe744de336a6a21bcfbfd75240071acdc7aa4',
        'verify_compact_teacher_native_rows.py': 'cb05b45f28347c9bd813551d35a599dad147faf10a66b2087cebee1bf0630141',
        'compact_teacher_reader.py': '56d315746ef08186622898e7bf19723951a87b73c89cfcb1c1f6719cbdf84b10'}
    assert all(files[n]['sha256'] == h for n,h in expected.items()), 'qualified reader identity changed'
    contract = dict(observed, kind='rank6_independent_storage_cpu_contract_v1',
                    task_id='da292c8e4a084b689f8b1daedbc42cbd', artifact='replay-rank6',
                    inventory_sha256=INVENTORY_SHA,
                    coverage_sha256=files['coverage.json']['sha256'],
                    rank_events_sha256=files['rank6-original-events.json']['sha256'],
                    runtime_source_binding_sha256=files['runtime-source-binding.json']['sha256'],
                    origins_sha256=files['rank6-origins.json']['sha256'],
                    registered_plan_file_sha256=files['registered-plan.json']['sha256'],
                    sources={n:s['sha256'] for n,s in files.items() if n.endswith('.py')},
                    scientific_acceptance=False, full_teacher_target_acceptance=False)
    return {'root': REMOTE, 'image': IMAGE, 'files': files, 'contract': contract}


def ssh(code, data=None):
    return subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
                           'lbin@10.100.35.112','python3 -c '+shlex.quote(code)],
                          input=data, text=True, capture_output=True, timeout=90)


def main():
    out = HERE/'rank6-independent-storage-launch.json'
    assert not out.exists(), 'prior launch record preserved'
    inspected = ssh(INSPECT)
    if inspected.returncode:
        raise RuntimeError(inspected.stderr)
    observed = json.loads(inspected.stdout)
    from clearml import Task
    task = Task.get_task(task_id='da292c8e4a084b689f8b1daedbc42cbd')
    artifact = task.artifacts['replay-rank6']
    assert str(task.status) == 'completed'
    assert (artifact.hash, artifact.size) == (observed['archive_sha256'], observed['archive_bytes'])
    p = payload(observed)
    result = ssh(DEPLOY, json.dumps(p))
    record = {'returncode':result.returncode, 'stdout':result.stdout, 'stderr':result.stderr,
              'contract':p['contract'], 'remote_root':REMOTE, 'scientific_acceptance':False}
    with out.open('x') as dst:json.dump(record,dst,indent=2)
    print(json.dumps(record),flush=True)
    return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())
