"""Guarded synthetic full-entry controls; no original inputs or retry."""
import base64
import hashlib
import json
import shlex
import subprocess

import launch_real_virtual_storage_ssh112 as original
import qualify_guard_first_supervisor_linux_ssh112 as lifecycle
from launch_phase_window_sqlite_profile_ssh112 import HARNESS

HERE=original.HERE
ROOT=HERE.parents[2]
REMOTE='/home/lbin/rbf-eta-full-entry-controls-20261019'


if __name__=='__main__':
    destination=HERE/'eta-full-entry-controls-launch-20261019.json'
    assert not destination.exists()
    prefix=original.JOB[:original.JOB.index('binding_raw=')]
    prefix=prefix.replace('os.sched_getaffinity(0)=={0}','os.sched_getaffinity(0)=={2}')
    prefix=prefix.replace('(8*1024**3,8*1024**3)','(192*1024**2,192*1024**2)')
    prefix=prefix.replace('signal.alarm(14400)','signal.alarm(240)')
    prefix=prefix.replace('from run_virtual_teacher_storage_qualification import qualify','')
    job=prefix+'''
sys.path.insert(0,str(root))
sys.path.insert(0,str(root/'docs/recover-before-fuse/teacher-compact-storage-20261014'))
(out/'tmp').mkdir();os.environ['TMPDIR']='/output/tmp'
for frozen in ('tools/event_track_v2x/compact_teacher_database.py','transvision/models/event_track_v2x/compact_witness_storage.py'):
 assert sha(root/frozen)==sha(code/frozen)
from check_eta_storage_entry_candidate import run_controls
try:
 result=run_controls()
 result.update(status='completed',CPU_affinity=[2],RAM_bytes=2*1024**3,swap_bytes=0,
  CUDA_disabled=True,network_disabled=True,memory_peak_bytes=int((cg/'memory.peak').read_text()),source_pins=p['source_pins'])
 raw=json.dumps(result,indent=2,allow_nan=False).encode();assert len(raw)<=1024**2
 (out/'profile.json').write_bytes(raw)
except BaseException as exc:
 (out/'terminal.json').write_text(json.dumps({'status':'failed','error_type':type(exc).__name__,'error':str(exc),'scientific_acceptance':False}))
 raise
else:
 (out/'terminal.json').write_text(json.dumps({'status':'completed','profile_sha256':hashlib.sha256(raw).hexdigest(),'scientific_acceptance':False}))
'''
    compile(job,'selected_pages_storage_controls','exec')
    files={'job.py':job.encode(),'harness.py':HARNESS.encode()}
    for name in ('check_selected_pages_storage_entry_candidate.py','check_selective_sqlite_page_cache_candidate.py',
        'check_clustered_sha_storage_entry_candidate.py','sequential_sha_pages_candidate.py','window_admission_page_cache_candidate.py',
        'selective_sqlite_page_cache_candidate.py','unbuffered_indexed_archive_candidate.py',
        'indexed_archive_from_binding_candidate.py','guard_first_container_supervisor_candidate.py','exact_container_wall_guard.py'):
        files[name]=(HERE/name).read_bytes()
    for name in ('run_virtual_teacher_storage_selected_pages_candidate.py','run_virtual_teacher_storage_clustered_sha_candidate.py','compact_verified_pages_release_hook_candidate.py'):
        files[str((HERE/name).relative_to(ROOT))]=(HERE/name).read_bytes()
    for name in ('check_eta_storage_entry_candidate.py','run_virtual_teacher_storage_eta_candidate.py',
        'compact_verified_pages_eta_candidate.py','periodic_storage_eta_candidate.py',
        'storage_stage_eta_candidate.py','sha_eta_pages_candidate.py','seal_storage_eta_candidate.py'):
        files[str((HERE/name).relative_to(ROOT))]=(HERE/name).read_bytes()
    for name,pin in {
        'tools/event_track_v2x/compact_teacher_reader.py':'56d315746ef08186622898e7bf19723951a87b73c89cfcb1c1f6719cbdf84b10',
        'tools/event_track_v2x/compact_teacher_database.py':'fce8ef35bfb2cfa9f1e1aacf25ff01d47722c04c4dca2bc4aeb7f4603360422a',
        'transvision/models/event_track_v2x/compact_witness_storage.py':'bdd6606ac6fa4030ba9b3766c95c1a5ad336b964e8a38e1b099a02748f6b0194',
        'tools/event_track_v2x/verify_compact_teacher_collection.py':'ed4df7fc528e46406cbcb3f25a1fe744de336a6a21bcfbfd75240071acdc7aa4'}.items():
        raw=(ROOT/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==pin;files[name]=raw
    contract={'software_result_sha256':json.loads((HERE/'real-virtual-storage-contract-20261015.json').read_bytes())['software_result_sha256'],
        'resource_contract':{'CPU_affinity':[2],'RAM_bytes':2*1024**3,'swap_bytes':0,'wall_seconds':240},
        'scope':'six synthetic ETA full-entry, failure and release controls; no original input mount or retry'}
    files['qualification-contract.json']=json.dumps(contract,indent=2).encode()
    pins={name:hashlib.sha256(raw).hexdigest() for name,raw in files.items()}
    files['source-pins.json']=json.dumps(pins).encode()
    deploy=lifecycle.DEPLOY
    deploy=deploy.replace(" assert '/' not in name", " rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts")
    anchor=" assert hashlib.sha256(raw).hexdigest()==spec['sha256'];(r/name).write_bytes(raw)"
    assert deploy.count(anchor)==1
    deploy=deploy.replace(anchor," assert hashlib.sha256(raw).hexdigest()==spec['sha256']\n f=r/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(raw)")
    value={'root':REMOTE,'files':{name:{'data':base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest()} for name,raw in files.items()}}
    run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112',
        'python3 -u -c '+shlex.quote(deploy)],input=json.dumps(value),capture_output=True,text=True,timeout=30)
    record={'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,'source_pins':pins,
        'real_inputs_mounted':False,'original_member_retried':False,'scientific_acceptance':False}
    with destination.open('x') as f:json.dump(record,f,indent=2)
    print(json.dumps(record));raise SystemExit(run.returncode)
