"""Actual production prefix import/closure controls; no archive binding read."""
import base64
import hashlib
import json
import shlex
import subprocess
from pathlib import Path
import launch_real_virtual_storage_selected_pages_candidate_ssh112 as entry
import qualify_guard_first_supervisor_linux_ssh112 as lifecycle
from launch_phase_window_sqlite_profile_ssh112 import HARNESS


if __name__=='__main__':
    receipt=entry.HERE/'eta-production-prefix-controls-launch-v2-20261019.json'
    assert not receipt.exists()
    contract=json.loads(entry.CONTRACT.read_bytes());entry.verify_contract(contract)
    from eta_storage_programs_candidate import programs
    prefix=programs()[0].split('binding_raw=',1)[0]
    prefix_pin=hashlib.sha256(prefix.encode()).hexdigest()
    suffix='''
sys.path.insert(0,str(root))
(out/'tmp').mkdir();os.environ['TMPDIR']='/output/tmp'
from check_eta_storage_entry_candidate import run_controls
result=run_controls()
result.update(status='completed',CPU_affinity=[0],RAM_bytes=2*1024**3,swap_bytes=0,
 CUDA_disabled=True,network_disabled=True,memory_peak_bytes=int((cg/'memory.peak').read_text()),
 production_prefix_sha256=PREFIX_PIN,source_pins=p['source_pins'],real_inputs_mounted=False)
raw=json.dumps(result,indent=2,allow_nan=False).encode();assert len(raw)<=1024**2
(out/'profile.json').write_bytes(raw)
(out/'terminal.json').write_text(json.dumps({'status':'completed','profile_sha256':hashlib.sha256(raw).hexdigest(),'scientific_acceptance':False}))
'''.replace('PREFIX_PIN',repr(prefix_pin))
    files={name:(entry.ROOT/name).read_bytes() for name in contract['candidate_sources']}
    files['docs/recover-before-fuse/teacher-compact-storage-20261014/run_virtual_teacher_storage_clustered_sha_candidate.py']=(entry.HERE/'run_virtual_teacher_storage_clustered_sha_candidate.py').read_bytes()
    files['window_admission_page_cache_candidate.py']=(entry.HERE/'window_admission_page_cache_candidate.py').read_bytes()
    files['sequential_sha_pages_candidate.py']=(entry.HERE/'sequential_sha_pages_candidate.py').read_bytes()
    files['check_clustered_sha_storage_entry_candidate.py']=(entry.HERE/'check_clustered_sha_storage_entry_candidate.py').read_bytes()
    for name in ('check_eta_storage_entry_candidate.py','run_virtual_teacher_storage_eta_candidate.py',
        'compact_verified_pages_eta_candidate.py','periodic_storage_eta_candidate.py',
        'storage_stage_eta_candidate.py','sha_eta_pages_candidate.py','seal_storage_eta_candidate.py',
        'durable_eta_log_candidate.py','sqlite_read_eta_candidate.py'):
        files[str((entry.HERE/name).relative_to(entry.ROOT))]=(entry.HERE/name).read_bytes()
    files['job.py']=(prefix+suffix).encode()
    harness=HARNESS.replace("'CPU':2","'CPU':0").replace("'--cpuset-cpus','2'","'--cpuset-cpus','0'")
    files['harness.py']=harness.encode()
    for name in ('guard_first_container_supervisor_candidate.py','exact_container_wall_guard.py',
                 'check_selected_pages_storage_entry_candidate.py','check_selective_sqlite_page_cache_candidate.py'):
        files[name]=(entry.HERE/name).read_bytes()
    control={'software_result_sha256':contract['software_result_sha256'],
        'resource_contract':{'CPU_affinity':[0],'RAM_bytes':2*1024**3,'swap_bytes':0,'wall_seconds':240},
        'scope':'actual production prefix then synthetic full entry; no archive binding/model input mounted'}
    control.update(attempt_id='synthetic-prefix',eta_extension={'authority':'112可以超过四小时，只要eta日志齐全','attempt_id':'synthetic-prefix','max_log_bytes':1048576})
    files['qualification-contract.json']=json.dumps(control,indent=2).encode()
    pins={n:hashlib.sha256(raw).hexdigest() for n,raw in files.items()}
    files['source-pins.json']=json.dumps(pins).encode()
    deploy=lifecycle.DEPLOY.replace('assert 2 not in occupied','assert 0 not in occupied').replace('CPU2 task','CPU0 task')
    deploy=deploy.replace(" assert '/' not in name"," rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts")
    deploy=deploy.replace(" assert hashlib.sha256(raw).hexdigest()==spec['sha256'];(r/name).write_bytes(raw)",
        " assert hashlib.sha256(raw).hexdigest()==spec['sha256']\n f=r/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(raw)")
    value={'root':'/home/lbin/rbf-eta-production-prefix-controls-v2-20261019',
        'files':{name:{'data':base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest()} for name,raw in files.items()}}
    run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112',
        'python3 -u -c '+shlex.quote(deploy)],input=json.dumps(value),capture_output=True,text=True,timeout=30)
    report={'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,'source_pins':pins,
        'production_prefix_sha256':prefix_pin,'real_inputs_mounted':False,'scientific_acceptance':False}
    receipt.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report));raise SystemExit(run.returncode)
