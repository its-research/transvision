"""Clean production-entry imports plus synthetic storage controls; no real archive."""
import base64
import hashlib
import json
import shlex
import subprocess

import launch_real_virtual_storage_guarded_unbuffered_candidate_ssh112 as candidate
import qualify_guard_first_supervisor_linux_ssh112 as lifecycle

HARNESS = r'''
from pathlib import Path
import json,hashlib,os,subprocess
r=Path(__file__).resolve().parent
contract=json.loads((r/'closure-contract.json').read_bytes())
(r/'qualification-contract.json').write_text(json.dumps(contract,indent=2))
p={'root':str(r),'code_root':'/home/lbin/rbf-virtual-storage-pipeline-controls-20261015',
 'user':str(os.getuid())+':'+str(os.getgid()),'resource_contract':contract['resource_contract'],
 'guard_sha256':hashlib.sha256((r/'exact_container_wall_guard.py').read_bytes()).hexdigest(),
 'request':{'source_pins':json.loads((r/'source-pins.json').read_bytes())}}
run=subprocess.run(['python3','-u',str(r/'generated-supervisor.py')],input=json.dumps(p),
 capture_output=True,text=True,timeout=80)
(r/'harness-client.json').write_text(json.dumps({'returncode':run.returncode,'stderr':run.stderr}))
assert run.returncode==0,run.stderr
state=json.loads((r/'supervision/supervisor-terminal.json').read_bytes())['final_state']
assert state['ExitCode']==0 and not state['Running'] and not state['OOMKilled']
result=json.loads((r/'output/dependency-closure.json').read_bytes())
assert result['status']=='completed' and result['storage_controls']['tests']==3
print(json.dumps({'status':'completed','container_exit_code':state['ExitCode'],
 'result_sha256':hashlib.sha256((r/'output/dependency-closure.json').read_bytes()).hexdigest()}))
'''


if __name__ == '__main__':
    c = candidate
    out = c.HERE/'storage-job-dependency-closure-linux-launch-20261015.json'
    assert not out.exists()
    prefix = c.programs()[0].split('binding_raw=',1)[0]
    assert prefix.count('p=json.load(sys.stdin)')==1
    job = prefix + """
assert 'compact_teacher_reader' in sys.modules
assert pathlib.Path(sys.modules['compact_teacher_reader'].__file__).as_posix()=='/job/tools/event_track_v2x/compact_teacher_reader.py'
assert pathlib.Path(sys.modules['verify_compact_teacher_collection'].__file__).as_posix()=='/job/tools/event_track_v2x/verify_compact_teacher_collection.py'
(out/'tmp').mkdir();os.environ['TMPDIR']='/output/tmp'
from check_unbuffered_storage_entry_candidate import run_controls
controls=run_controls()
result={'status':'completed','storage_controls':controls,'full_original_entry_prefix_sha256':p['prefix_sha256'] if 'prefix_sha256' in p else None,
 'source_pins':p['source_pins'],'reader_path':sys.modules['compact_teacher_reader'].__file__,
 'verifier_path':sys.modules['verify_compact_teacher_collection'].__file__,
 'real_archive_opened':False,'scientific_acceptance':False}
(out/'dependency-closure.json').write_text(json.dumps(result,indent=2))
"""
    compile(job,'clean_storage_entry_dependency_closure','exec')
    files = {'job.py':job.encode(),'generated-supervisor.py':c.programs()[1].encode(),
        'harness.py':HARNESS.encode()}
    for name in c.SOURCE_NAMES + ('check_unbuffered_storage_entry_candidate.py',):
        f=c.HERE/name;files[str(f.relative_to(c.ROOT))]=f.read_bytes()
    for name in ('compact_teacher_reader.py','verify_compact_teacher_collection.py'):
        f=c.ROOT/'tools/event_track_v2x'/name;files[str(f.relative_to(c.ROOT))]=f.read_bytes()
    for name in ('guard_first_container_supervisor_candidate.py','exact_container_wall_guard.py'):
        files[name]=(c.HERE/name).read_bytes()
    pins={name:hashlib.sha256(raw).hexdigest() for name,raw in files.items()}
    files['source-pins.json']=json.dumps(pins).encode()
    original=json.loads((c.HERE/'real-virtual-storage-contract-20261015.json').read_bytes())
    contract={'software_result_sha256':original['software_result_sha256'],
        'resource_contract':{'CPU_affinity':[0],'RAM_bytes':2*1024**3,'swap_bytes':0,
            'wall_seconds':60,'image':original['resource_contract']['image']},
        'scope':'clean real-job import prefix and tiny synthetic controls; no real archive/request'}
    files['closure-contract.json']=json.dumps(contract).encode()
    deploy=lifecycle.DEPLOY.replace('assert 2 not in occupied','assert 0 not in occupied').replace('CPU2 task','CPU0 task')
    deploy=deploy.replace(" assert '/' not in name", " rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts")
    deploy=deploy.replace(" assert hashlib.sha256(raw).hexdigest()==spec['sha256'];(r/name).write_bytes(raw)",
        " assert hashlib.sha256(raw).hexdigest()==spec['sha256'];(r/name).parent.mkdir(parents=True,exist_ok=True);(r/name).write_bytes(raw)")
    compile(deploy,'deploy_clean_closure','exec')
    value={'root':'/home/lbin/rbf-storage-job-dependency-closure-controls-20261015',
        'files':{name:{'data':base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest()} for name,raw in files.items()}}
    run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -u -c '+shlex.quote(deploy)],input=json.dumps(value),
        capture_output=True,text=True,timeout=30)
    record={'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,
        'full_production_prefix_sha256':hashlib.sha256(prefix.encode()).hexdigest(),
        'source_pins':{name:spec['sha256'] for name,spec in value['files'].items()},
        'real_archive_opened':False,'scientific_acceptance':False}
    with out.open('x') as stream:json.dump(record,stream,indent=2)
    print(json.dumps(record))
    raise SystemExit(run.returncode)
