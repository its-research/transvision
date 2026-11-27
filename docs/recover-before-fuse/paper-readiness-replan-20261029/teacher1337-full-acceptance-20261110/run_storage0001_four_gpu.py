"""Dispatch original0001 Linux lossless storage after the actual index24 closes."""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import sys

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value,stream,indent=2)
        stream.write('\n')


def module(name,path,pin):
    assert sha(path) == pin
    spec = importlib.util.spec_from_file_location(name,path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['preflight','launch','observe'])
    args = parser.parse_args()
    prepared = json.loads((ROOT/'storage0001-four-gpu-route-preparation.json').read_bytes())
    entry = Path(prepared['entry'])
    assert entry == ROOT/'storage0001_four_gpu_entry.py'
    raw = entry.read_bytes()
    assert len(raw) == prepared['entry_bytes'] and sha(entry) == prepared['entry_SHA256']
    assert prepared['automatic_retry'] is False
    assert prepared['actual_prior_index24_external_closure_required'] is True
    assert prepared['host_parent'] == '/root/.clearml/cache'
    cache = json.loads((ROOT/'2080ti-cache-mount-source-proof.json').read_bytes())
    assert cache['task_id'] == 'ed07e50ed7e046d487311a757e2e1de9' and cache['task_status'] == 'completed'
    assert cache['cache_bind_sources_observed_in_task_logs'] == [prepared['host_parent']]
    os.environ['CLEARML_API_HOST'] = prepared['API']
    os.environ['CLEARML_FILES_HOST'] = prepared['destination']
    from clearml import Task
    from clearml.backend_api.session import Session
    session = Session()
    attempt = ROOT/'storage0001-four-gpu-attempt-once.json'
    if args.mode == 'observe':
        state = json.loads(attempt.read_bytes())
        task = Task.get_task(task_id=state['task_id'])
        task.reload()
        print(json.dumps(dict(task_id=task.id,status=str(task.status),worker=task.data.to_dict().get('last_worker'),
                              artifacts={k:dict(bytes=v.size,sha256=v.hash) for k,v in task.artifacts.items()})))
        return
    receiver = module('closed_index24_prerequisite',ROOT/'verify_original7_once.py',
                      'cbc312577f6245c707e0c0ddeee7b6e08d1b3e7cafb0ed51ee7698b94baf5afc')
    predecessor = receiver.prior24()
    assert not attempt.exists()
    gate = module('frozen2080ti_physical_gate',Path(prepared['physical_gate']),prepared['physical_gate_SHA256'])
    def fresh():
        workers = gate.api(session,'workers','get_all',{})['workers']
        queues = gate.api(session,'queues','get_all',{})['queues']
        candidates = gate.gate(workers,queues,datetime.datetime.now(datetime.timezone.utc))
        return dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),candidates=candidates,
                    workers=[{k:w.get(k) for k in ['id','last_activity_time','task','queues']}
                             for w in workers if w['id'].startswith('ubuntu26-2:gpu')])
    admission = fresh()
    prepared_controls = json.loads((ROOT/'storage0001-canonical-controls.json').read_bytes())
    assert prepared_controls['actual_container_exit_code'] == 0
    assert prepared_controls['real_teacher_payload_opened'] is False and prepared_controls['passed'] is True
    assert prepared_controls['entry_SHA256'] == prepared['entry_SHA256']
    plan = dict(sequence='0001',seed=1337,prior_index24=predecessor,
                real_index24_external_closure_verified_on112=True,
                frozen_preparation_SHA256=prepared['frozen_preparation_SHA256'],numeric_oracle_execution=False,preparation_SHA256=sha(ROOT/'storage0001-four-gpu-route-preparation.json'),
                synthetic_controls_SHA256=sha(ROOT/'storage0001-canonical-controls.json'),
                automatic_retry=False,original_storage_and_independent_byte_assertions_unchanged=True,
                user_instruction='继续完成teacher1337的全部验收，先收口0094并更新合格索引，再推进剩余22个序列。',
                resource_reply='查找clearml上空闲四卡')
    canonical = json.dumps(plan,sort_keys=True,separators=(',',':'),allow_nan=False)
    plan_sha = hashlib.sha256(canonical.encode()).hexdigest()
    if args.mode == 'preflight':
        print(json.dumps(dict(admission=admission,plan=plan,plan_SHA256=plan_sha,Task_created=False)))
        return
    state = dict(at=datetime.datetime.now().astimezone().isoformat(),stage='create_requested',task_id=None,
                 entry_SHA256=prepared['entry_SHA256'],plan_SHA256=plan_sha,plan=plan,
                 admission=admission,automatic_retry=False)
    save(attempt,state)
    def record():
        attempt.write_text(json.dumps(state,indent=2)+'\n')
    try:
        task = Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
            task_name='teacher1337 original0001 Linux four-card lossless storage once 20261110',
            task_type=Task.TaskTypes.testing,detect_repository=False)
        state['task_id'] = task.id
        record()
        assert len(task.id) == 32 and all(c in '0123456789abcdef' for c in task.id)
        host_namespace = prepared['host_parent']+'/'+prepared['host_prefix']+task.id
        arguments = '-e CLEARML_AGENT_FORCE_TASK_INIT=0 -e CLEARML_FILES_HOST=http://10.100.34.118:8081 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility -v '+host_namespace+':/Volumes/Data/test/recover-before-fuse -v '+host_namespace+'/output:/output'
        container = dict(image=prepared['image'],arguments=arguments,setup_shell_script='')
        script = dict(repository='',entry_point=entry.name,working_dir='.',diff=raw.decode(),
                      requirements={'pip':'clearml==2.1.5'},binary='python')
        gate.api(session,'tasks','edit',dict(task=task.id,script=script,container=container))
        task.output_uri = prepared['destination']
        task.set_parameters({'General/plan':canonical,'General/plan_SHA256':plan_sha})
        task.reload()
        assert task.data.script.diff == raw.decode() and task.data.to_dict()['container'] == container
        assert task.get_parameters()['General/plan'] == canonical
        assert receiver.prior24() == predecessor
        state['enqueue_admission'] = fresh()
        state.update(stage='enqueue_requested',host_namespace=host_namespace,container=container)
        record()
        Task.enqueue(task,queue_id=prepared['queue'])
        state['stage'] = 'submitted'
        record()
        print(json.dumps(state))
    except BaseException as exc:
        state.update(stage='failed_preserve_no_retry',error_type=type(exc).__name__,error=str(exc))
        record()
        raise


if __name__ == '__main__':
    main()
