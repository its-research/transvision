"""One separately authorized full native0087 driver qualification inside Linux.

Outer controller must verify idle112, physical resources, image and saved bytes.
No launch on import, Task mutations, resource caps, GPU disabling or auto retry.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback

SCOPE='teacher3407_native_source_factor_full0087_entry_qualification_once'
MANIFEST_SHA='235690ce3e619606add1c7ebd8a09f8d2e107e321f53e9d0e0829943891d0120'
IMAGE='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()

def authority(grant,plan_sha):
    assert grant['scope']==SCOPE and grant['approved'] is True
    assert grant['direct_human_reply_received'] is True
    assert type(grant['execution_count']) is int and grant['execution_count']==1
    assert grant['qualification_input_lock_SHA256']==plan_sha
    assert grant['sequence']=='0087' and grant['events']==20 and grant['labels']==17307
    assert grant['semantic_ATOL_RTOL']==[1e-8,1e-8] and grant['factor_ATOL_RTOL']==[1e-4,1e-4]
    assert grant['automatic_retry'] is False and grant['live_task_switch_authorized'] is False
    assert grant['new_resource_caps_or_GPU_disabling_authorized'] is False

def source_inputs(plan):
    assert plan['scope']==SCOPE and plan['container_image']==IMAGE
    assert plan['input_manifest_SHA256']==MANIFEST_SHA
    for folder,records in [('/candidate',plan['qualification_sources']),('/base',plan['base_sources'])]:
        for name,pin in records.items():
            assert Path(name).name==name and not (Path(folder)/name).is_symlink()
            assert sha(Path(folder)/name)==pin
    for name,pin in plan['input_files'].items():
        path=Path(name)
        assert any(path.is_relative_to(Path(root)) for root in ('/archives','/references','/input','/baseline'))
        assert sha(path)==pin
    assert sha('/base/candidate-input-manifest.json')==MANIFEST_SHA
    assert sha('/candidate/source-lock.json')==plan['driver_source_lock_SHA256']

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--plan',type=Path,required=True)
    ap.add_argument('--plan-sha256',required=True);ap.add_argument('--authorization',type=Path,required=True)
    a=ap.parse_args();assert platform.system()=='Linux' and not sys.flags.optimize
    assert sha(a.plan)==a.plan_sha256
    plan=json.loads(a.plan.read_bytes());grant=json.loads(a.authorization.read_bytes());authority(grant,a.plan_sha256)
    source_inputs(plan)
    out=Path('/output');assert out.is_dir() and not (out/'qualification-start.json').exists()
    admission=json.loads((out/'resource-admission.json').read_bytes())
    assert admission['purpose']=='independent_teacher_single_pass_numeric'
    assert admission['container_image']==IMAGE and admission['resource_admission_passed'] is True
    assert admission['input_manifest_sha256']==MANIFEST_SHA
    assert admission['single_pass_source_closure_sha256']==plan['driver_source_lock_SHA256']
    assert admission['new_CPU_RAM_thread_affinity_or_GPU_limits_added'] is False
    assert set(admission['CPU_affinity'])==set(os.sched_getaffinity(0))
    begin=time.monotonic();started=datetime.datetime.now(datetime.timezone.utc).isoformat()
    def save(name,value):
        with (out/name).open('x') as f:json.dump(value,f,indent=2,allow_nan=False)
    save('qualification-start.json',dict(scope=SCOPE,at=started,plan_SHA256=a.plan_sha256,
        authorization_SHA256=sha(a.authorization),automatic_retry=False))
    numeric=reader=None;failure=None
    try:
        cmd=[sys.executable,'-B','/candidate/supervise_single_pass_sequence.py',
            '--driver-directory','/candidate','--attempt','/output/attempt','--sequence','0087','--',
            '--manifest','/base/candidate-input-manifest.json','--manifest-sha256',MANIFEST_SHA,
            '--source-lock','/candidate/source-lock.json','--source-lock-sha256',plan['driver_source_lock_SHA256'],
            '--base-entry-root','/base','--runtime-package','/input/runtime-and-references.tar.gz',
            '--reference-bundle','/references','--output','/output/attempt/sequence-output',
            '--resource-admission','/output/resource-admission.json',
            '--resource-admission-sha256',sha(out/'resource-admission.json'),
            '--archive-root','/archives','--sequence','0087']
        with (out/'supervisor.stdout.log').open('xb') as stdout,(out/'supervisor.stderr.log').open('xb') as stderr:
            numeric=subprocess.run(cmd,stdout=stdout,stderr=stderr).returncode
        save('supervisor-exit.json',dict(exit_code=numeric,automatic_retry=False))
        assert numeric==0
        cmd=[sys.executable,'-B','/candidate/read_native0087_qualification.py',
            '--manifest','/base/candidate-input-manifest.json','--source-lock','/candidate/source-lock.json',
            '--source-lock-sha256',plan['driver_source_lock_SHA256'],'--base-entry-root','/base',
            '--baseline','/baseline','--attempt','/output/attempt','--output','/output/native0087-readback.json']
        with (out/'reader.stdout.log').open('xb') as stdout,(out/'reader.stderr.log').open('xb') as stderr:
            reader=subprocess.run(cmd,stdout=stdout,stderr=stderr).returncode
        save('reader-exit.json',dict(exit_code=reader,automatic_retry=False))
        assert reader==0
        source_inputs(plan)
        assert sha(a.plan)==a.plan_sha256
    except BaseException:
        failure=traceback.format_exc();save('failure.json',dict(traceback=failure,automatic_retry=False))
        raise
    finally:
        save('qualification-terminal.json',dict(scope=SCOPE,
            at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            numeric_exit=numeric,reader_exit=reader,failure=failure,
            wall_seconds=time.monotonic()-begin,automatic_retry=False,
            actual_launch_identity_and_saved_byte_readback_still_required=True,
            full46_teacher_accepted=False,live_task_switch_authorized=False,
            priority_training_admitted=False,formal_resource_comparison=False))

if __name__=='__main__':main()
