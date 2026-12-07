"""Native commit/causal-delivery readback after independently sealed storage.

No original forward-result export and no factor/teacher numerical acceptance.
The existing combined entry point and its reference-export gate stay unchanged.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
REMOTE = '/home/lbin/rbf-teacher-rank6-native-commit-only-20261015'

RUNNER = r'''
import os,sys,json,time,signal,hashlib
from pathlib import Path
from verify_compact_teacher_collection import decoded_stream
from compact_teacher_reader import open_compressed
from verify_compact_teacher_native_rows import verify_native_rows
from run_rank6_independent_storage import native_scope
p=json.load(sys.stdin);cg=Path('/sys/fs/cgroup')
assert sorted(os.sched_getaffinity(0))==[0]
assert (cg/'memory.max').read_text().strip()==str(2*1024**3)
assert (cg/'memory.swap.max').read_text().strip()=='0'
quota,period=map(int,(cg/'cpu.max').read_text().split());assert quota==period
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['NVIDIA_VISIBLE_DEVICES']=='void'
assert not list(Path('/dev').glob('nvidia*'))
def pinned(name):
 raw=(Path('/job')/name).read_bytes()
 assert hashlib.sha256(raw).hexdigest()==p['sources'][name]
 return json.loads(raw)
for name,digest in p['sources'].items():
 assert hashlib.sha256((Path('/job')/name).read_bytes()).hexdigest()==digest
prior=pinned('prior-storage.json');assert prior['status']=='completed'
assert prior['members']==35 and prior['witnesses']==97128 and len(prior['databases'])==5
assert prior['all_original_member_bindings_verified'] is True and prior['all_witnesses_independently_decoded'] is True
assert prior['scientific_acceptance'] is False and prior['full_teacher_target_acceptance'] is False
assert prior['source_sha256']['compact_teacher_reader.py']==p['sources']['compact_teacher_reader.py']
assert prior['source_sha256']['verify_compact_teacher_collection.py']==p['sources']['verify_compact_teacher_collection.py']
root=Path('/collection/collected');manifest_raw=(root/'compact-storage.json').read_bytes()
assert hashlib.sha256(manifest_raw).hexdigest()==p['manifest_sha256']==prior['manifest_sha256']
proof=json.loads(manifest_raw);assert proof['archive_sha256']==prior['archive_sha256']
coverage=pinned('coverage.json');rank=coverage['ranks'][6]
assert rank['rank']==6 and (rank['sha256'],rank['bytes'])==(proof['archive_sha256'],proof['archive_bytes'])
registered=pinned('registered-plan.json');sources=pinned('runtime-source-binding.json')
canonical=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
assert hashlib.sha256(canonical(registered)).hexdigest()==coverage['recipe_sha256']
assert sources['source_archive']==registered['source'] and len(sources['expected_runtime_sources'])==128
groups=pinned('rank6-original-events.json');assert set(groups)=={s['sequence_id'] for s in rank['expected_sequences']}
entries={e['original_name']:e for e in proof['files']};assert len(entries)==35
assert {x['member'] for x in prior['databases']}=={n for n,x in entries.items() if x['encoding']=='shared_witness_sqlite_v2+gzip'}
output=Path('/output');scratch=output/'scratch';scratch.mkdir(exist_ok=False)
def progress(value):print(json.dumps(dict(value,observed_at=time.time())),flush=True)
def deadline(*args):raise TimeoutError('four-hour native commit readback limit reached')
signal.signal(signal.SIGALRM,deadline);signal.alarm(14400)
reports=[]
try:
 for sequence in rank['expected_sequences']:
  sid=sequence['sequence_id'];prefix='rank-6/'+sid+'/'
  def member(name):return decoded_stream(root,entries[prefix+name])
  headers=[]
  for name in ('plan.json','receipt.json'):
   with member(name) as stream:raw=stream.read()
   e=entries[prefix+name];assert len(raw)==e['original_bytes'] and hashlib.sha256(raw).hexdigest()==e['original_sha256']
   headers.append(json.loads(raw))
  plan,receipt=headers;entry=entries[prefix+'sequence-0.sqlite']
  native_scope(plan,receipt,sequence,registered,entry['original_sha256'])
  assert plan['source_sha256']==sources['expected_runtime_sources']
  assert len(groups[sid])==sequence['events'] and hashlib.sha256(canonical(groups[sid])).hexdigest()==sequence['events_sha256']
  with open_compressed(root/entry['stored_name'],stored_sha256=entry['stored_sha256'],decoded_sha256=entry['decoded_sha256'],decoded_bytes=entry['decoded_bytes'],scratch_parent=scratch,max_scratch_bytes=8*1024**3,min_free_bytes=8*1024**3) as db:
   report=verify_native_rows(db,plan,receipt,groups[sid],member)
  reports.append(report);progress({'stage':'native_commit_sequence_verified','sequence':sid,'events':report['events']})
 assert len(reports)==5 and sum(x['events'] for x in reports)==703
 assert not list(scratch.iterdir())
 assert hashlib.sha256((root/'compact-storage.json').read_bytes()).hexdigest()==p['manifest_sha256']
 for name,digest in p['sources'].items():
  assert hashlib.sha256((Path('/job')/name).read_bytes()).hexdigest()==digest
 result={'status':'completed','kind':'rank6_native_commit_only_readback_v1','sequences':reports,'events':703,'prior_storage_receipt_sha256':p['sources']['prior-storage.json'],'manifest_sha256':p['manifest_sha256'],'source_sha256':p['sources'],'finished_at':time.time(),'original_final_model_factors_accepted':False,'numerical_teacher_targets_accepted':False,'full_teacher_target_acceptance':False,'scientific_acceptance':False}
 with (output/'native-commit.json').open('x') as f:json.dump(result,f,indent=2)
 progress({'stage':'rank6_native_commit_readback_complete','events':703,'scientific_acceptance':False})
except BaseException as error:
 with (output/'failure.json').open('x') as f:json.dump({'error_type':type(error).__name__,'error':str(error),'at':time.time(),'scientific_acceptance':False},f,indent=2)
 raise
'''


def main():
    out=HERE/'rank6-native-commit-only-launch-20261015.json'
    if out.exists():raise FileExistsError('prior launch preserved; inspect its handle')
    # Reuse exactly the already exercised resource supervisor. Add a required
    # predecessor completion check; no existing admission check is removed.
    supervisor_path=HERE/'launch_rank6_storage_readback_only_ssh112.py'
    assert hashlib.sha256(supervisor_path.read_bytes()).hexdigest()=='e0a82c0db5963c1543a1b77ee62c0584316a9aa03c013ede5347bd24a103df71'
    spec=importlib.util.spec_from_file_location('qualified_storage_supervisor',supervisor_path)
    supervisor=importlib.util.module_from_spec(spec);spec.loader.exec_module(supervisor)
    guard="""assert not Path('/proc/937200').exists(),'storage readback still active'
prior=Path('/home/lbin/rbf-teacher-rank6-storage-readback-only-20261015')
assert json.loads((prior/'supervisor-terminal.json').read_bytes())['returncode']==0
assert hashlib.sha256((prior/'output/independent-storage.json').read_bytes()).hexdigest()=='c254d8560b30f872bda507247cf19fad6851011ca4f4a42ab267ffca14e98f88'
"""
    anchor='assert not root.exists() and not root.is_symlink()'
    assert supervisor.DEPLOY.count(anchor)==1
    deploy=supervisor.DEPLOY.replace(anchor,anchor+'\n'+guard)
    coverage_raw=(HERE/'teacher1337-full-cohort-coverage-contract.json').read_bytes()
    assert hashlib.sha256(coverage_raw).hexdigest()=='276f8179f5a0dbff39a791f3563eb0a2a0a82575581aed8bcbac0505ec799e84'
    coverage=json.loads(coverage_raw)
    raw=Path(coverage['original_events_file']).read_bytes();assert hashlib.sha256(raw).hexdigest()==coverage['original_events_sha256']
    events=json.loads(raw)['events'];assert len(events)==7445
    groups={s['sequence_id']:[e for e in events if e['sequence_id']==s['sequence_id']] for s in coverage['ranks'][6]['expected_sequences']}
    assert sum(map(len,groups.values()))==703
    receipt_raw=(HERE.parent/'teacher-authorized-restart-20261011/metadata-readback-20261014/receipt.json').read_bytes()
    assert hashlib.sha256(receipt_raw).hexdigest()==coverage['registered_artifacts']['receipt']['sha256']
    registered=dict(json.loads(receipt_raw)['plan']);assert registered.pop('cache_relative_root')=='cache/cache-v2'
    canonical=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
    assert hashlib.sha256(canonical(registered).encode()).hexdigest()==coverage['recipe_sha256']
    files={'runner.py':RUNNER,'inventory.json':(HERE/'rank6-original-member-inventory.json').read_text(),'coverage.json':coverage_raw.decode(),'registered-plan.json':canonical(registered),'rank6-original-events.json':canonical(groups),'runtime-source-binding.json':(HERE/'original-runtime-source-binding.json').read_text(),'prior-storage.json':(HERE/'rank6-independent-storage-readback-only-20261015/independent-storage.json').read_text(),'run_rank6_independent_storage.py':(HERE/'run_rank6_independent_storage.py').read_text()}
    for name in ('compact_teacher_reader.py','verify_compact_teacher_collection.py','verify_compact_teacher_native_rows.py'):
        files[name]=(REPO/'tools/event_track_v2x'/name).read_text()
    pins={n:hashlib.sha256(v.encode()).hexdigest() for n,v in files.items()}
    assert pins['prior-storage.json']=='c254d8560b30f872bda507247cf19fad6851011ca4f4a42ab267ffca14e98f88'
    assert pins['runtime-source-binding.json']=='2138b7bcc1146dbb11cdbd9965f9de14c528747d47eece15436bce11a096df88'
    assert pins['rank6-original-events.json']=='e26399748bd8d88ada7babb7644b587c6873b41a9d7ce39c5abe00deecabafd5'
    assert pins['verify_compact_teacher_native_rows.py']=='cb05b45f28347c9bd813551d35a599dad147faf10a66b2087cebee1bf0630141'
    p={'root':REMOTE,'image':supervisor.IMAGE,'manifest_sha256':supervisor.MANIFEST,'inventory_sha256':supervisor.INVENTORY,'sources':pins,'files':{n:{'text':v,'sha256':pins[n]} for n,v in files.items()}}
    compile(RUNNER,'runner.py','exec');compile(deploy,'supervisor','exec')
    done=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -u -c '+shlex.quote(deploy)],input=json.dumps(p),text=True,capture_output=True,timeout=30)
    record={'returncode':done.returncode,'stdout':done.stdout,'stderr':done.stderr,'sources':pins,'launcher_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'supervisor_sha256':hashlib.sha256(deploy.encode()).hexdigest(),'remote_root':REMOTE,'scientific_acceptance':False,'scope':'703 original native commit/delivery events only; no model-reference export, factor or teacher numeric acceptance'}
    with out.open('x') as f:json.dump(record,f,indent=2)
    print(json.dumps(record))
    if done.returncode:raise SystemExit(done.returncode)


if __name__=='__main__':main()
