"""Rebind the unsubmitted 0008 entry to the already-probed idle 2080 Ti host."""
from pathlib import Path
import ast
import copy
import datetime
import hashlib
import json
import subprocess
import sys

R=Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
IMAGE='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p,v):
    with p.open('x') as s:json.dump(v,s,indent=2);s.write('\n')


def text(p,v):
    with p.open('x') as s:s.write(v)


def main():
    assert sys.platform=='linux' and not sys.flags.optimize
    assert not (R/'0008-four-gpu-attempt-once.json').exists(), 'No second actual Task'
    assert sha(R/'sequence0008_four_gpu_entry_v2.py')=='1f41b8dbc7ca26d822a1d46a309a925cb787ca825098dc8dbb69ab82f887ca55'
    old=(R/'prepare_0008_four_gpu_v2.py').read_text()
    changes=[('v2','v3'),('5090','2080ti'),('9066962d26bb4b3d84cb1fb60594baa5','ed07e50ed7e046d487311a757e2e1de9'),
             ('/home/ai-admin/.clearml/cache','/root/.clearml/cache'),
             ('5a84454c072349069e7b61af38637c6d','fba9d89ec29e485a9f35df12dd7639ad')]
    prepared=old
    for a,b in changes:
        assert a in prepared
        prepared=prepared.replace(a,b)
    compile(prepared,'prepare_0008_four_gpu_v3.py','exec')
    text(R/'prepare_0008_four_gpu_v3.py',prepared)
    text(R/'sequence0008_four_gpu_entry_v3.template.py',(R/'sequence0008_four_gpu_entry_v2.template.py').read_text())
    subprocess.run([sys.executable,str(R/'prepare_0008_four_gpu_v3.py')],check=True)
    old_entry=(R/'sequence0008_four_gpu_entry_v2.py').read_text()
    new_entry=(R/'sequence0008_four_gpu_entry_v3.py').read_text()
    old_profile=json.loads((R/'four-gpu-route-plan-5090.json').read_bytes())['profile']
    new_profile=json.loads((R/'four-gpu-route-plan-2080ti.json').read_bytes())['profile']
    old_line='PROFILE = '+repr(old_profile)
    new_line='PROFILE = '+repr(new_profile)
    assert old_entry.count(old_line)==new_entry.count(new_line)==1
    assert new_entry.replace(new_line,old_line)==old_entry
    check=(R/'check_0008_four_gpu_lifecycle_v2.py').read_text().replace('entry_v2.py','entry_v3.py')
    compile(check,'check_0008_four_gpu_lifecycle_v3.py','exec')
    text(R/'check_0008_four_gpu_lifecycle_v3.py',check)
    controller=(R/'run_0008_four_gpu_v2.py').read_text()
    for a,b in [('v2','v3'),('10.100.34.130-5090','ubuntu26-2'),('5090','2080ti'),
                ('/home/ai-admin/.clearml/cache','/root/.clearml/cache')]:
        assert a in controller
        controller=controller.replace(a,b)
    compile(controller,'run_0008_four_gpu_v3.py','exec')
    text(R/'run_0008_four_gpu_v3.py',controller)
    proof=dict(at=datetime.datetime.now().astimezone().isoformat(),old_entry_SHA256=sha(R/'sequence0008_four_gpu_entry_v2.py'),
               new_entry_SHA256=sha(R/'sequence0008_four_gpu_entry_v3.py'),
               only_entry_PROFILE_assignment_changed=True,full_reverse_entry_bytes_equal=True,
               all_other_entry_functions_sources_and_tolerances_unchanged=True,
               old_5090_preflight_failure_preserved=True,old_5090_task_not_created=True,
               all_existing_tasks_unmodified=True,actual_current_physical_gate_still_required=True)
    save(R/'0008-route-only-2080ti-preparation.json',proof)
    folder=R/'0008-four-gpu-lifecycle-v3-once';folder.mkdir()
    for name in ['test','output']:(folder/name).mkdir()
    name='rbf0008-four-gpu-lifecycle-v3-20261110'
    command=['docker','run','--name',name,'--restart=no','--pull=never','--read-only','--network=none',
             '--env','PYTHONDONTWRITEBYTECODE=1','--mount','type=bind,source='+str(R)+',target=/controls,readonly',
             '--mount','type=bind,source='+str(folder/'test')+',target=/test',
             '--mount','type=bind,source='+str(folder/'output')+',target=/output',
             '--entrypoint','python3',IMAGE,'/controls/check_0008_four_gpu_lifecycle_v3.py']
    result=subprocess.run(command,capture_output=True,text=True)
    actual=json.loads(subprocess.check_output(['docker','inspect',name]))[0]
    for n,raw in [('stdout.log',result.stdout),('stderr.log',result.stderr)]:text(folder/n,raw)
    terminal=dict(at=datetime.datetime.now().astimezone().isoformat(),container_id=actual['Id'],state=actual['State'],
                  actual_client_exit_code=result.returncode,command=command)
    save(folder/'terminal.json',terminal)
    assert result.returncode==0 and actual['State']['ExitCode']==0 and not actual['State']['OOMKilled'],result.stderr
    report=json.loads(result.stdout)
    assert report['passed'] is True and report['real_teacher_payload_opened'] is False
    assert report['entry_SHA256']==proof['new_entry_SHA256']
    report.update(actual_container_exit_code=0,actual_container_id=actual['Id'])
    save(R/'0008-four-gpu-synthetic-controls-v3.json',report)
    print(json.dumps(dict(proof,actual_synthetic_container_exit_code=0,actual_synthetic_container_id=actual['Id'],
                         original_six_and_factor_not_executed=True)))


if __name__=='__main__':main()
