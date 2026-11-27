"""Prepare one explicitly authorized A100 migration; preserve both failed attempts."""
from pathlib import Path
import ast
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
OUT = ROOT / '0008-a100-migration-20261113'
PROBE = '8c96696d54c14d069f61acdf18dfe820'
INDEX = 'cab4ec4da6a53b3c2a56f1491abaee8191f2527a46547b7f5fab25daad06f1b6'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(p, text):
    with Path(p).open('x') as f:
        f.write(text)

def save(p, value):
    write(p, json.dumps(value, indent=2) + '\n')

def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    from clearml import Task
    from clearml.backend_api.session import Session
    from clearml.backend_api.services import events
    probe = Task.get_task(task_id=PROBE)
    assert str(probe.status) == 'completed'
    assert probe.data.to_dict()['last_worker'] == '10.100.34.18-A100:gpu0,1,2,3'
    readback = ROOT / 'a100-child-isolation-readback-once'
    proof = json.loads((readback / 'readback-proof.json').read_bytes())
    report = json.loads((readback / 'report.json').read_bytes())
    assert proof['all_registered_artifacts_full_SHA_read_back_on112']
    for name, pin in proof['files'].items():
        assert sha(readback / name) == pin['sha256']
    assert report['status'] == 'synthetic_child_isolation_passed'
    assert report['actual_probe_parent_exit_code'] == report['proof']['actual_child_returncode'] == 0
    logs = Session().send(events.GetTaskLogRequest(task=PROBE, order='asc', navigate_earlier=True, batch_size=1000)).response.events
    mounts = set()
    for e in logs:
        msg = e.get('msg', '') if isinstance(e, dict) else e.msg
        mounts.update(re.findall(r"(/[^\s'\"]+):/clearml_agent_cache", msg))
    assert mounts == {'/home/ai-admin/.clearml/cache'}, mounts
    terminal = ROOT / '0008-native-numeric-on112-once/numeric.terminal.json'
    native = json.loads(terminal.read_bytes())
    state = json.loads(subprocess.check_output(['docker','inspect','rbf1337-0008-native-112-numeric-once']))[0]
    assert native['actual_client_exit_code'] == state['State']['ExitCode'] == 139
    assert not state['State']['Running'] and not state['State']['OOMKilled']
    check = subprocess.run([sys.executable, str(ROOT / 'run_0008_native_index27_on112.py'), 'check-prior'], capture_output=True, text=True)
    assert check.returncode == 0 and check.stdout.strip() == '26', (check.stdout, check.stderr)
    assert sha(ROOT / 'index26-0001-output/original1337-twentysix-targets-twentysix-factors-current-source-join-20261110.json') == INDEX
    assert not (ROOT / '0008-cache-route-repair-attempt-once.json').exists()
    OUT.mkdir()
    save(OUT / 'prior-native-failure.json', dict(container_id=state['Id'], terminal=native,
        terminal_SHA256=sha(terminal), original_failure_preserved=True, cause_not_established=True,
        files=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
               for p in sorted((ROOT/'0008-native-numeric-on112-once').rglob('*')) if p.is_file()],
        user_instruction='按照2027一样，找一个空闲的四卡work进行', automatic_retry=False))
    save(OUT / 'cache-mount-proof.json', dict(task_id=PROBE, worker=report['worker'],
        cache_bind_sources_observed_in_task_logs=sorted(mounts), report_SHA256=sha(readback/'report.json'),
        all_registered_probe_artifacts_read_back=True, credentials_or_full_configuration_saved=False))
    save(OUT / 'index26-prior-check.json', dict(index_SHA256=INDEX, qualified_sequences=26,
        check_exit_code=check.returncode, stdout=check.stdout, stderr=check.stderr))
    prepared = json.loads((ROOT/'0008-four-gpu-preparation-v4.json').read_bytes())
    old = Path(prepared['entry']).read_text()
    assert sha(prepared['entry']) == prepared['entry_SHA256'] == 'c2683e437c90e87492cabd8e900941ddfceefca68ca9b06dc0860ecd6e05d7de'
    node = next(n for n in ast.parse(old).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PROFILE' for t in n.targets))
    old_line = old.splitlines()[node.lineno-1]
    profile = dict(key='a100',host='10.100.34.18-A100',GPU_name_contains='A100',
        workers={'10.100.34.18-A100:gpu0,1,2,3':[0,1,2,3]},
        task_name='teacher1337 0008 A100 migration after native139 once 20261113')
    new_line = 'PROFILE = ' + repr(profile)
    new = old.replace(old_line,new_line,1)
    assert new.replace(new_line,old_line,1) == old
    entry = OUT/'sequence0008_a100.py'
    compile(new,str(entry),'exec');write(entry,new)
    gate = Path('/home/lbin/rbf-teacher1337-four-A100-route-preparation-20261109/dispatch_once.py')
    assert sha(gate) == 'add6d203d69efd4417946ccfbc8288c672163692a4ba4b30037d8adde3e64256'
    prepared.update(entry=str(entry),entry_bytes=entry.stat().st_size,entry_SHA256=sha(entry),
        physical_gate=str(gate),physical_gate_SHA256=sha(gate),profile=profile,
        queue='9350f33af13a448da8339eb7bea52fdf',host_output_parent='/home/ai-admin/.clearml/cache',
        cache_mount_source_proof_SHA256=sha(OUT/'cache-mount-proof.json'),
        A100_GPU_type_routing_replaced_by_actual_2080ti_identity=False,
        current_qualified_index_SHA256=INDEX, prior_native_failure_SHA256=sha(OUT/'prior-native-failure.json'),
        prior_native_numeric_execution_started=True, original_v4_restored_byte_equal=True,
        a100_synthetic_probe=PROBE, at=datetime.datetime.now().astimezone().isoformat())
    save(OUT/'preparation.json',prepared)
    test = (ROOT/'check_0008_four_gpu_lifecycle_v4.py').read_text().replace('/controls/sequence0008_four_gpu_entry_v4.py','/candidate/sequence0008_a100.py')
    write(OUT/'check_lifecycle.py',test)
    for d in ['test','output']:(OUT/d).mkdir()
    cmd = ['docker','run','--name','rbf0008-a100-migration-controls-20261113','--restart=no','--pull=never',
        '--read-only','--network=none','--env','PYTHONDONTWRITEBYTECODE=1','--env','TMPDIR=/test',
        '--mount',f'type=bind,source={ROOT},target=/controls,readonly',
        '--mount',f'type=bind,source={OUT},target=/candidate,readonly',
        '--mount',f'type=bind,source={OUT}/test,target=/test',
        '--mount',f'type=bind,source={OUT}/output,target=/output',
        '--entrypoint','python3',prepared['image'],'-B','/candidate/check_lifecycle.py']
    run=subprocess.run(cmd,capture_output=True,text=True)
    write(OUT/'controls.stdout',run.stdout);write(OUT/'controls.stderr',run.stderr)
    inspect=json.loads(subprocess.check_output(['docker','inspect','rbf0008-a100-migration-controls-20261113']))[0]
    save(OUT/'controls-terminal.json',dict(command=cmd,actual_client_exit_code=run.returncode,state=inspect['State'],container_id=inspect['Id']))
    assert run.returncode == inspect['State']['ExitCode'] == 0 and not inspect['State']['OOMKilled'],run.stderr
    controls=json.loads(run.stdout.strip().splitlines()[-1])
    controls.update(actual_container_exit_code=0)
    save(OUT/'synthetic-controls.json',controls)
    controller=(ROOT/'run_0008_four_gpu_v4.py').read_text()
    replacements=[("ROOT/'0008-four-gpu-preparation-v4.json'","ROOT/'0008-a100-migration-20261113/preparation.json'"),
        ("ROOT/'sequence0008_four_gpu_entry_v4.py'","ROOT/'0008-a100-migration-20261113/sequence0008_a100.py'"),
        ("'/root/.clearml/cache'","'/home/ai-admin/.clearml/cache'"),
        ("ROOT/'2080ti-cache-mount-source-proof.json'","ROOT/'0008-a100-migration-20261113/cache-mount-proof.json'"),
        ("ROOT/'0008-cache-route-repair-attempt-once.json'","ROOT/'0008-a100-migration-20261113/attempt-once.json'"),
        ('frozen2080ti_physical_gate','frozen_A100_physical_gate'),('ubuntu26-2:gpu','10.100.34.18-A100:gpu'),
        ("ROOT/'0008-four-gpu-synthetic-controls-v4.json'","ROOT/'0008-a100-migration-20261113/synthetic-controls.json'"),
        ('teacher1337 original0008 explicit cache route repair v4 once 20261110',profile['task_name'])]
    for before,after in replacements:
        assert before in controller,before
        controller=controller.replace(before,after)
    controller=controller.replace('import sys\n','import sys\nimport subprocess\n')
    anchor='    predecessor = receiver.prior24()\n'
    guard='''    assert not (ROOT/'0008-cache-route-repair-attempt-once.json').exists()
    checked = subprocess.run([sys.executable,str(ROOT/'run_0008_native_index27_on112.py'),'check-prior'],capture_output=True,text=True)
    assert checked.returncode == 0 and checked.stdout.strip() == '26'
    assert sha(ROOT/'index26-0001-output/original1337-twentysix-targets-twentysix-factors-current-source-join-20261110.json') == prepared['current_qualified_index_SHA256']
    assert sha(ROOT/'0008-a100-migration-20261113/prior-native-failure.json') == prepared['prior_native_failure_SHA256']
    failed_native=json.loads(subprocess.check_output(['docker','inspect','rbf1337-0008-native-112-numeric-once']))[0]
    assert not failed_native['State']['Running'] and failed_native['State']['ExitCode'] == 139
    admitted=Task.get_task(task_id=prepared['a100_synthetic_probe'])
    assert str(admitted.status) == 'completed'
'''
    assert controller.count(anchor)==1
    controller=controller.replace(anchor,anchor+guard)
    controller=controller.replace("        return dict(at_utc=", "        assert candidates == ['10.100.34.18-A100:gpu0,1,2,3']\n        return dict(at_utc=")
    controller=controller.replace("    canonical = json.dumps(plan", "    plan.update(current_qualified_sequences=26,current_qualified_index_SHA256=prepared['current_qualified_index_SHA256'],prior_native_numeric_exit_code=139,prior_native_failure_SHA256=prepared['prior_native_failure_SHA256'],user_instruction='按照2027一样，找一个空闲的四卡work进行',migration_does_not_establish_segfault_root_cause=True)\n    canonical = json.dumps(plan")
    compile(controller,'controller.py','exec');write(OUT/'controller.py',controller)
    print(json.dumps(dict(entry_SHA256=sha(entry),controller_SHA256=sha(OUT/'controller.py'),
        numerical_code_unchanged=True,synthetic_controls_passed=True,qualified_sequences=26,Task_created=False)))

if __name__=='__main__':main()
