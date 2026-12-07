"""Source-bound first attempts for original teacher1337/0078 and0087 only.

Each action is explicit and has an exclusive claim. No0010 retry, optimized
teacher3407 pilot, new math, resource cap, task stop or numerical retry exists here.
"""
from pathlib import Path
import argparse
import base64
import datetime
import hashlib
import importlib.util
import json
import shlex
import subprocess

P = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
CASES = {'0077': {'rank':4, 'events':90, 'readback_stamp':'0320', 'source_stamp':'0320', 'source_control_folder':P/'rank4-sequence0077-original-source-preparation', 'job_stamp':'0435', 'inventory_sha':'8a19cc2b4f2f284f994c043eda10906d4dc65ab968959c46575bc75876a1808a', 'entry_sha':'1e14cc79d2a366890ee97556398bdbc81302d2feb0818ec01bb7eba5ba5970de'}}


def now():
    return datetime.datetime.now().astimezone().isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024**2), b''):
            h.update(b)
    return h.hexdigest()


def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def config(sid):
    assert sid in CASES
    c = dict(CASES[sid], sid=sid)
    c['local'] = P / f'sequence{sid}-original-raw-numeric-preparation'
    c['source_output'] = Path('/Volumes/Data/test/recover-before-fuse/teacher1337-rank4-sequence0077-source-four-lane-readback-20261028T0320')
    c['source_receipt'] = c['source_output'] / f'sequence{sid}-original-source-terminal-readback.json'
    c['sample'] = f"/home/lbin/rbf-teacher1337-rank{c['rank']}-sequence{sid}-source-stream-20261028T{c['source_stamp']}/selected{sid}"
    c['root'] = f"/home/lbin/rbf-teacher1337-sequence{sid}-original-raw-prepared-20261028T{c['job_stamp']}"
    c['container'] = f'rbf-teacher1337-seq{sid}-original-raw-numeric-20261028'
    c['entry'] = c['local'] / f'run_sequence{sid}_original_raw_numeric.py'
    c['contract'] = c['local'] / f'sequence{sid}-original-raw-numeric-contract.json'
    assert c['entry'].is_file() and sha(c['entry']) == c['entry_sha']
    return c


def ssh_json(code, payload=None, retain_failure=False):
    r = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
                        'lbin@10.100.35.112','python3 -c '+shlex.quote(code)],
                       input=json.dumps(payload) if payload is not None else None,
                       capture_output=True, text=True)
    if r.returncode:
        if retain_failure:
            return {'SSH_observed_exit_code':r.returncode, 'stdout':r.stdout,
                    'stderr':r.stderr, 'remote_action_failed':True}
        raise RuntimeError('Remote action/observation failed; preserve current tasks: '+r.stderr[-1000:])
    value = json.loads(r.stdout)
    value['SSH_observed_exit_code'] = r.returncode
    return value


def source_gate(c):
    receipt = c['source_receipt']
    terminal = Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/rank4-sequence0077-original-source-preparation/complete-rank4-sequence0077-source-readback-observed-exit.json')
    if not receipt.exists() or not terminal.exists():
        return {'complete_source_readback':False, 'contract_created':False,
                'numeric_started':False, 'source_readback_job_untouched':True}
    assert json.loads(terminal.read_bytes())['observed_collector_exit_code'] == 0
    if c['sid'] == '0087':
        corrected = receipt.with_name('sequence0087-original-source-terminal-readback-rank3-provenance-corrected.json')
        if corrected.exists():
            correction = json.loads(corrected.read_bytes())['metadata_correction']
            assert correction['kind'] == 'collection_rank_label_only'
            assert correction['prior_receipt_sha256'] == sha(receipt)
            assert correction['expected_original_rank'] == c['rank'] == 3
            assert correction['original_rank3_inventory_sha256'] == c['inventory_sha']
            assert correction['all7_local_original_SHA_independently_reread'] is True
            receipt = corrected
            c['source_receipt'] = corrected
    source = json.loads(receipt.read_bytes())
    index_path = BASE / 'teacher1337-metadata-revalidation-20261023/current-original-artifact-and-phase-index-20261025/index.json'
    assert sha(index_path) == 'c790f27d1b5637196f7bc4eb75435bda002bc0870c74407517abe227817d0cf9'
    index = json.loads(index_path.read_bytes())
    inventory_path = P.parent / f"teacher-compact-storage-20261014/remaining-teacher-complete-inventory-readback-20261015/rank-{c['rank']}.json"
    assert sha(inventory_path) == c['inventory_sha']
    index_pins = {str(Path(r['path']).resolve()):r['sha256'] for r in index['source_pins']}
    assert index_pins[str(inventory_path.resolve())] == c['inventory_sha']
    inventory = json.loads(inventory_path.read_bytes())
    registered = next(r for r in index['registered_archives'] if r['rank'] == c['rank'])
    assert inventory['archive_sha256'] == registered['registered_sha256'] == source['registered_archive_SHA_before_and_after']
    assert inventory['archive_bytes'] == registered['registered_bytes'] == source['registered_archive_bytes_before_and_after']
    members = {Path(r['name']).name:{'bytes':r['bytes'],'sha256':r['sha256']}
               for r in inventory['files'] if r['name'].startswith(f"rank-{c['rank']}/{c['sid']}/")}
    spec = importlib.util.spec_from_file_location('only_source_gate_'+c['sid'], c['entry'])
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    entry.validate_source_proof(source, members)
    for row in source['all7_selected_files_external_full_SHA_readback']:
        f = Path(row['path']).absolute()
        assert f.is_relative_to(c['source_output']) and not any(p.is_symlink() for p in (f,*f.parents))
        assert f.stat().st_size == row['bytes'] and sha(f) == row['sha256']
    return {'complete_source_readback':True, 'source':source, 'members':members,
            'source_receipt_sha256':sha(receipt), 'original_inventory_sha256':c['inventory_sha'],
            'member_pins_from_independent_original_inventory':True, 'numeric_started':False}


def build(c):
    from clearml import Task
    gate = source_gate(c)
    assert gate['complete_source_readback'], 'Full selected input readback still pending; do not build or run'
    assert not c['contract'].exists()
    task = Task.get_task(task_id='da292c8e4a084b689f8b1daedbc42cbd')
    task.reload()
    artifact = task.artifacts[f"replay-rank{c['rank']}"]
    source = gate['source']
    assert str(task.status) == 'completed'
    assert artifact.size == source['registered_archive_bytes_before_and_after']
    assert artifact.hash == source['registered_archive_SHA_before_and_after']
    common = P / 'sequence0060-original-numeric-preparation'
    metadata = {}
    for key, name in [('sources','original-oracle-container-probe-files.json'),
                      ('constructor','seed1337-cache-admission-constructor-inputs.json')]:
        raw = (common / name).read_bytes()
        target = c['local'] / name
        assert not target.exists()
        target.write_bytes(raw)
        metadata[key] = {'name':name, 'bytes':len(raw), 'sha256':sha(target)}
    assert metadata['sources']['sha256'] == 'b0f8a69a11f9a677f55470af50834f59dc3d0f8f632aa488893cd6d864e19a47'
    assert metadata['constructor']['sha256'] == '85d9b2fcb8e02fc841dea9984d90fe23b9e2914a168eb25df383f08d88825b1f'
    members = c['local'] / f"sequence{c['sid']}-original-members.json"
    save(members, {'archive_bytes':artifact.size, 'archive_sha256':artifact.hash,
                   'files':gate['members'], 'physical_SQLite_is_original_archive_bytes':True,
                   'original_inventory_sha256':c['inventory_sha'],
                   'source_index_sha256':'c790f27d1b5637196f7bc4eb75435bda002bc0870c74407517abe227817d0cf9'})
    metadata['members'] = {'name':members.name, 'bytes':members.stat().st_size, 'sha256':sha(members)}
    frozen = c['local'] / f"sequence{c['sid']}-original-source-ready.json"
    assert not frozen.exists()
    frozen.write_bytes(c['source_receipt'].read_bytes())
    metadata['source_ready'] = {'name':frozen.name, 'bytes':frozen.stat().st_size, 'sha256':sha(frozen)}
    contract = {'kind':f"original_teacher1337_sequence{c['sid']}_raw_six_oracles_v1",
                'sequence_id':c['sid'], 'seed':1337, 'source_task':task.id,
                'archive_bytes':artifact.size, 'archive_sha256':artifact.hash,
                'expected_events':c['events'], 'first_numeric_attempt_only':True,
                'prior0010_failure_retried':False,
                'input_manifest_sha256':'5fc8aaf8fe0d78d1aa864b5860952aba43c1631e35a5594a800c865e0bb0e7de',
                'metadata':metadata,
                'runner':{'name':c['entry'].name,'bytes':c['entry'].stat().st_size,'sha256':sha(c['entry'])},
                'image':IMAGE, 'raw_source_root':c['sample'],
                'resources':{'CPU_RAM_affinity_BLAS_CUDA_caps_added':False,
                             'minimum_available_RAM_bytes':8*1024**3,
                             'free_disk_reserve_bytes':8*1024**3,
                             'private_decoded_database_scratch_bytes':0,
                             'process_peak_disk_not_yet_measured':True},
                'ATOL_RTOL':[1e-8,1e-8], 'factor_reference_and_full46_gates_not_replaced':True,
                'teacher3407_modified':False, 'automatic_retry':False, 'full46_accepted':False}
    save(c['contract'], contract)
    preflight = c['local'] / 'preflight_original_raw_inputs.py'
    text = """from pathlib import Path
import importlib.util,json,sys
P=Path('/job')
spec=importlib.util.spec_from_file_location('real_raw_source_preflight',P/ENTRY)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
c,docs,driver,refs,admission,events,checkpoint=m.prepare(P/CONTRACT,sys.argv[1],lambda value:None)
assert 'torch' not in sys.modules
print(json.dumps({'sequence':c['sequence_id'],'events':len(events),'all7_original_source_SHA_passed':True,'all32692_original_input_SHA_passed':True,'all51_original_oracle_sources_SHA_passed':True,'model_cache_constructor_and_complete_event_order_passed':True,'resources':m.runtime_contract(),'CacheAdmission_constructor_executed':True,'numeric_oracle_called':False,'driver_verify_sequence_called':False,'private_database_created':False}))
""".replace('ENTRY',repr(c['entry'].name)).replace('CONTRACT',repr(c['contract'].name))
    compile(text, str(preflight), 'exec')
    assert not preflight.exists()
    preflight.write_text(text)
    save(c['local'] / 'source-ready-contract-built.json', {
        'at':now(), 'sequence':c['sid'], 'source_receipt_sha256':sha(c['source_receipt']),
        'contract_sha256':sha(c['contract']), 'preflight_sha256':sha(preflight),
        'registered_original_artifact_fresh_rechecked':True,
        'numeric_started':False, 'actual_Linux_input_preflight_still_required':True})
    return {'source_bound_contract_built':True, 'sequence':c['sid'], 'numeric_started':False}


DEPLOY = r'''
from pathlib import Path
import json,sys,hashlib,subprocess,shutil,os
p=json.load(sys.stdin);root=Path(p['root']);assert not root.exists() and not any(x.is_symlink() for x in (root,*root.parents))
assert p['sid'] in ('0077',)
assert subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',p['image']],text=True).strip()==p['image']
mem={x.split(':')[0]:int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()}
assert mem['MemAvailable']>8*1024**3 and shutil.disk_usage(root.parent).free>8*1024**3
sample=Path(p['sample']);assert sample.is_dir() and not any(x.is_symlink() for x in (sample,*sample.parents))
assert sum(len(x['text'].encode()) for x in p['files'].values())<2*1024**2
root.mkdir();(root/'output').mkdir();namespace=root/'namespace';namespace.mkdir()
sources=Path('/home/lbin/rbf-teacher-oracle-container-probe-20261015/source-freezes')
shutil.copytree(sources,namespace/'source-freezes',copy_function=os.link)
(namespace/'artifacts').mkdir();(namespace/'receipts').mkdir()
for name,pin in p['files'].items():
 assert Path(name).name==name;raw=pin['text'].encode();assert hashlib.sha256(raw).hexdigest()==pin['sha256']
 with (root/name).open('xb') as f:f.write(raw)
R='/Volumes/Data/test/recover-before-fuse';inputs=Path('/home/lbin/rbf-teacher-seed1337-inputs-bounded-20261015')
cmd=['docker','run','--rm','--pull=never','--name','rbf-teacher1337-seq'+p['sid']+'-raw-input-preflight-20261028','--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--user=1000:1000','--workdir=/output']
for src,dst,ro in [(namespace,R,True),(inputs/'artifacts',R+'/artifacts',True),(inputs/'receipts',R+'/receipts',True),(inputs,'/inputs',True),(sample,'/sample',True),(root,'/job',True),(root/'output','/output',False)]:
 cmd+=['--mount','type=bind,src='+str(src)+',dst='+dst+(',readonly' if ro else '')]
cmd+=['--entrypoint=/usr/bin/python3.12',p['image'],'-B','/job/preflight_original_raw_inputs.py',p['contract_sha256']]
assert not any(x.startswith(('--cpus','--cpuset','--memory','--pids-limit')) for x in cmd)
r=subprocess.run(cmd,capture_output=True,text=True)
out={'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'remote_root':str(root),'image':p['image'],'numeric_started':False,'resource_caps_added':False}
(root/'source-input-preflight-terminal.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out));raise SystemExit(r.returncode)
'''


def deploy(c):
    contract = json.loads(c['contract'].read_bytes())
    assert contract['runner']['sha256'] == sha(c['entry'])
    names = [c['entry'].name, c['contract'].name, 'preflight_original_raw_inputs.py']
    names += [r['name'] for r in contract['metadata'].values()]
    files = {n:{'text':(c['local']/n).read_text(),'sha256':sha(c['local']/n)} for n in names}
    claim = c['local'] / 'source-input-preflight-local-once.json'
    save(claim, {'at':now(),'root':c['root'],'contract_sha256':sha(c['contract']),
                 'files':{n:r['sha256'] for n,r in files.items()},'numeric_started':False})
    value = ssh_json(DEPLOY, {'sid':c['sid'],'root':c['root'],'sample':c['sample'],
                             'image':IMAGE,'files':files,'contract_sha256':sha(c['contract'])},
                     retain_failure=True)
    save(c['local'] / 'source-input-preflight-observed.json', {'at':now(),**value})
    assert value['SSH_observed_exit_code'] == 0 and value.get('returncode') == 0
    return value


LAUNCH = r'''
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,time
p=json.load(sys.stdin);root=Path(p['root']);sid=p['sid'];assert sid in ('0077',)
pre=json.loads((root/'source-input-preflight-terminal.json').read_text());assert pre['returncode']==0 and pre['numeric_started'] is False
observed=json.loads(pre['stdout']);assert observed['sequence']==sid and observed['events']==p['events']
for key in ('all7_original_source_SHA_passed','all32692_original_input_SHA_passed','all51_original_oracle_sources_SHA_passed','model_cache_constructor_and_complete_event_order_passed'):
 assert observed[key] is True
assert observed['numeric_oracle_called'] is observed['driver_verify_sequence_called'] is False
assert observed['CacheAdmission_constructor_executed'] is True
for name,pin in p['files'].items():
 f=root/name;assert f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest()==pin
contract=json.loads((root/p['contract']).read_bytes());assert contract['sequence_id']==sid and contract['first_numeric_attempt_only'] is True
assert contract['prior0010_failure_retried'] is False
assert contract['expected_events']==p['events'] and contract['raw_source_root']==p['sample']
name=p['container'];assert name not in subprocess.check_output(['docker','ps','-a','--format','{{.Names}}'],text=True).splitlines()
active=set(subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines())
allowed={'rbf-teacher1337-seq0079-original-numeric-20261027','rbf-teacher1337-seq0032-original-numeric-20261027','rbf-teacher1337-seq0047-original-numeric-20261027','rbf-teacher1337-seq0060-original-numeric-20261028','rbf-teacher1337-seq0078-original-raw-numeric-20261028','rbf-teacher1337-seq0087-original-raw-numeric-20261028'}
known0084='rbf-teacher1337-seq0084-original-raw-numeric-20261028'
allowed.add(known0084)
assert active<=allowed,'unknown active containers; preserve and reassess'
if known0084 in active:
 existing=json.loads(subprocess.check_output(['docker','inspect',known0084],text=True))[0]
 assert existing['State']['Running'] is True,'known0084 must still be running'
 assert existing['Config']['Image']==p['image'],'known0084 image changed'
 assert existing['Config']['Entrypoint']==['/usr/bin/python3.12']
 assert existing['Config']['Cmd']==['-B', '/job/run_sequence0084_original_raw_numeric.py', '--contract', '/job/sequence0084-original-raw-numeric-contract.json', '--contract-sha256', '38bb5963dcc680cada9fd12f3abb202d43f9d78785a231c85754c6760d42b708', '--output', '/output/verification'],'known0084 frozen contract command changed'
 assert existing['Config']['User']=='1000:1000' and existing['Config']['WorkingDir']=='/output'
 assert existing['HostConfig']['ReadonlyRootfs'] is True
assert subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',p['image']],text=True).strip()==p['image']
mem={x.split(':')[0]:int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()};free=shutil.disk_usage(root).free
assert mem['MemAvailable']>8*1024**3 and free>8*1024**3
R='/Volumes/Data/test/recover-before-fuse';inputs=Path('/home/lbin/rbf-teacher-seed1337-inputs-bounded-20261015');sample=Path(p['sample'])
cmd=['docker','run','--pull=never','--name',name,'--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--user=1000:1000','--workdir=/output']
for src,dst,ro in [(root/'namespace',R,True),(inputs/'artifacts',R+'/artifacts',True),(inputs/'receipts',R+'/receipts',True),(inputs,'/inputs',True),(sample,'/sample',True),(root,'/job',True),(root/'output','/output',False)]:
 cmd+=['--mount','type=bind,src='+str(src)+',dst='+dst+(',readonly' if ro else '')]
cmd+=['--entrypoint=/usr/bin/python3.12',p['image'],'-B','/job/'+p['entry'],'--contract','/job/'+p['contract'],'--contract-sha256',p['files'][p['contract']],'--output','/output/verification']
assert not any(x.startswith(('--cpus','--cpuset','--memory','--pids-limit')) for x in cmd)
launch={'at':time.time(),'sequence':sid,'seed':1337,'events':p['events'],'first_numerical_attempt':True,'prior0010_failure_retried':False,'teacher3407_optimized_pilot_used':False,'CPU_RAM_affinity_BLAS_CUDA_caps_added':False,'private_decoded_database_scratch_bytes':0,'MemAvailable':mem['MemAvailable'],'free_bytes':free,'command':cmd,'source_pins':p['files'],'automatic_retry':False}
with (root/'numeric-launch-once.json').open('x') as f:json.dump(launch,f,indent=2)
pid=os.fork()
if pid:
 result={'supervisor_PID':pid,'container_name':name,'remote_root':str(root),'sequence':sid,'first_numeric_attempt_started':True,'numeric_accepted':False,'automatic_retry':False}
 (root/'numeric-supervisor.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True);sys.exit(0)
os.setsid();fd=os.open('/dev/null',os.O_RDONLY);os.dup2(fd,0);os.close(fd)
fd=os.open(str(root/'numeric-supervisor.log'),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);os.dup2(fd,1);os.dup2(fd,2);os.close(fd)
try:
 with (root/'numeric-progress.log').open('x') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
 (root/'numeric-supervisor-terminal.json').write_text(json.dumps({'at':time.time(),'observed_container_exit_code':r.returncode,'container_name':name,'sequence':sid,'source_pins':p['files'],'automatic_retry':False,'full46_accepted':False},indent=2)+'\n')
finally:os._exit(0)
'''


def launch(c):
    observed = json.loads((c['local']/'source-input-preflight-observed.json').read_bytes())
    assert observed['SSH_observed_exit_code'] == observed['returncode'] == 0
    contract = json.loads(c['contract'].read_bytes())
    names = [c['entry'].name,c['contract'].name] + [r['name'] for r in contract['metadata'].values()]
    payload = {key:c[key] for key in ('sid','root','sample','container','events')}
    payload.update(image=IMAGE, contract=c['contract'].name, entry=c['entry'].name,
                   files={n:sha(c['local']/n) for n in names})
    save(c['local']/'first-original-raw-numeric-launch-local-once.json',
         {'at':now(),'payload':payload,'numeric_retry':False,'teacher3407_modified':False})
    value = ssh_json(LAUNCH, payload, retain_failure=True)
    save(c['local']/'first-original-raw-numeric-launch-observed.json', {'at':now(),**value})
    assert value['SSH_observed_exit_code'] == 0 and value.get('first_numeric_attempt_started') is True
    return value


OBSERVE = r'''
from pathlib import Path
import json,os,subprocess,sys,time
p=json.load(sys.stdin);root=Path(p['root']);a=json.loads(subprocess.check_output(['docker','inspect',p['container']],text=True))[0];state=a['State'];threads=[]
if state['Running']:
 for f in (Path('/proc')/str(state['Pid'])/'task').glob('*/stat'):
  try:
   raw=f.read_text();v=raw[raw.rfind(')')+2:].split();threads.append({'TID':int(f.parent.name),'state':v[0],'CPU_seconds':(int(v[11])+int(v[12]))/os.sysconf('SC_CLK_TCK')})
  except (OSError,ProcessLookupError):pass
log=root/'numeric-progress.log';progress=[]
if log.exists():
 for line in log.read_text().splitlines()[-15:]:
  try:progress.append(json.loads(line))
  except ValueError:progress.append({'unparsed_line':line[:300]})
term=root/'numeric-supervisor-terminal.json'
print(json.dumps({'at':time.time(),'sequence':p['sid'],'container_state':state,'threads':threads,'CPU_total_seconds':sum(t['CPU_seconds'] for t in threads),'last_progress':progress,'terminal':json.loads(term.read_text()) if term.exists() else None,'new_resource_caps':{k:a['HostConfig'].get(k) for k in ('NanoCpus','CpuQuota','CpusetCpus','Memory','MemorySwap')},'numeric_accepted':False,'process_modified':False}))
'''


def observe(c, output):
    assert output and output.is_absolute() and not output.exists()
    value = ssh_json(OBSERVE, {'root':c['root'],'container':c['container'],'sid':c['sid']})
    save(output, value)
    return value


COLLECT = r'''
from pathlib import Path
import base64,hashlib,json,subprocess,sys
p=json.load(sys.stdin);root=Path(p['root']);term=root/'numeric-supervisor-terminal.json'
a=json.loads(subprocess.check_output(['docker','inspect',p['container']],text=True))[0]
if not term.exists():print(json.dumps({'terminal':False,'container_state':a['State'],'source_not_restarted':True}));raise SystemExit(0)
output=root/'output/verification';expected={'binding.json','sequence-numeric-result.json','terminal.json','failure.json'}
if output.exists():assert {f.name for f in output.iterdir()}<=expected
files={}
for f in list(root.glob('*.json'))+list(root.glob('*.py'))+list(root.glob('numeric-*.log'))+list(output.glob('*.json')):
 if not f.is_file():continue
 assert not any(x.is_symlink() for x in (f,*f.parents))
 raw=f.read_bytes();files[str(f.relative_to(root))]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'base64':base64.b64encode(raw).decode()}
print(json.dumps({'terminal':True,'container_state':a['State'],'files':files,'source_deleted':False}))
'''


def collect(c, output):
    assert output and output.is_absolute() and output.is_relative_to(BASE)
    assert not output.exists() and not any(p.is_symlink() for p in (output,*output.parents))
    value = ssh_json(COLLECT, {'root':c['root'],'container':c['container']})
    if not value['terminal']:
        return value
    output.mkdir()
    pins = {}
    for name, pin in value['files'].items():
        relative = Path(name)
        assert not relative.is_absolute() and '..' not in relative.parts
        raw = base64.b64decode(pin['base64'], validate=True)
        assert len(raw) == pin['bytes'] and hashlib.sha256(raw).hexdigest() == pin['sha256']
        f = output / relative
        f.parent.mkdir(parents=True,exist_ok=True)
        with f.open('xb') as target:
            target.write(raw)
        assert sha(f) == pin['sha256']
        pins[name] = {'path':str(f),'bytes':len(raw),'sha256':sha(f)}
    save(output/'all-attempt-files-full-SHA-readback.json', pins)
    term = json.loads((output/'numeric-supervisor-terminal.json').read_bytes())
    if term['observed_container_exit_code'] != 0:
        save(output/'failed-first-attempt-preserved.json', {'terminal':term,'automatic_retry':False})
        raise RuntimeError('Failed first numerical attempt preserved; no retry')
    assert value['container_state']['Status'] == 'exited' and value['container_state']['ExitCode'] == 0
    assert sha(output/c['entry'].name) == c['entry_sha']
    assert sha(output/c['contract'].name) == sha(c['contract'])
    end = json.loads((output/'output/verification/terminal.json').read_bytes())
    numeric_file = output/'output/verification/sequence-numeric-result.json'
    numeric = json.loads(numeric_file.read_bytes())
    assert end['status'] == 'completed' and end['sequence_numeric_passed'] is True
    assert end['contract_sha256'] == sha(c['contract']) and end['numeric_result_sha256'] == sha(numeric_file)
    assert numeric['unchanged_six_oracles_complete'] is True
    assert numeric['numeric']['targets']['events'] == c['events']
    assert numeric['numeric']['runtime_raw_cache203_context']['complete_original_sequence'] is True
    assert numeric['numeric']['action']['capacity_undecided_counted_as_optimal'] is False
    assert numeric['original_raw_SQLite_no_compact_adapter'] is True
    for pin in pins.values():
        assert sha(pin['path']) == pin['sha256']
    receipt = {'at':now(),'sequence':c['sid'],'seed':1337,'events':c['events'],
               'source_task':'da292c8e4a084b689f8b1daedbc42cbd',
               'original_six_numeric_oracles_passed':True,'all_attempt_files_full_SHA_readback':True,
               'original_SQLite_no_compact_adapter':True,'actual_supervisor_container_exit_code':0,
               'SSH_observed_exit_code':value['SSH_observed_exit_code'],'ATOL_RTOL':[1e-8,1e-8],
               'contract_sha256':sha(c['contract']), 'source_aware_full46_join_still_required':True,
               'factor_reference_export_and_parity_accepted':False,
               'teacher3407_modified':False,'full46_accepted':False,'full_A_K_complete':False,
               'source_deleted':False,'automatic_retry':False}
    save(output/f"sequence{c['sid']}-original-six-oracle-terminal-readback.json", receipt)
    return receipt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['gate','build','deploy-preflight','launch','observe','collect'])
    ap.add_argument('--sequence',choices=sorted(CASES),required=True)
    ap.add_argument('--output',type=Path)
    a = ap.parse_args()
    c = config(a.sequence)
    if a.action == 'gate':
        gate = source_gate(c)
        value = {k:v for k,v in gate.items() if k not in ('source','members')}
    elif a.action == 'build':
        value = build(c)
    elif a.action == 'deploy-preflight':
        value = deploy(c)
    elif a.action == 'launch':
        value = launch(c)
    elif a.action == 'observe':
        value = observe(c,a.output)
    else:
        value = collect(c,a.output)
    print(json.dumps(value))


if __name__ == '__main__':
    main()
