"""Linux preparation; preserve the frozen physical gate with routing substitutions."""
from pathlib import Path
import ast
import base64
import copy
import datetime
import hashlib
import json
import sys
import types

ROOT = Path(__file__).resolve().parent
ORIGINAL = Path('/home/lbin/rbf-teacher1337-four-A100-route-preparation-20261109/dispatch_once.py')
ORIGINAL_SHA = 'add6d203d69efd4417946ccfbc8288c672163692a4ba4b30037d8adde3e64256'
HELPERS = {'restrict_numerical_child.py': '52ca1b43018141e084d56a2f9508f7e9ef23c7b0c9947492c5a3539aa349edd1',
           'probe_child_restrictions.py': '32be8a51e368b662c20449915a1a1fe353139feff66f585919ba3ae73f668107'}
PROFILES = {
    '5090': dict(host='10.100.34.130-5090', name='5090', queue='5a84454c072349069e7b61af38637c6d', queue8='e02ffdb014bd40469d9df9d24d5c0138'),
    '2080ti': dict(host='ubuntu26-2', name='2080 Ti', queue='fba9d89ec29e485a9f35df12dd7639ad', queue8='9f096a047a6c426fae3650186aebd8ff')}


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    original = ORIGINAL.read_bytes()
    assert hashlib.sha256(original).hexdigest() == ORIGINAL_SHA
    sources = {}
    for name, pin in HELPERS.items():
        raw = (ROOT / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == pin
        compile(raw, name, 'exec')
        sources[name] = dict(bytes=len(raw), sha256=pin, base64=base64.b64encode(raw).decode())
    template = (ROOT / 'four_gpu_route_entry.template.py').read_text()
    records = []
    for key, config in PROFILES.items():
        profile = dict(key=key, host=config['host'], GPU_name_contains=config['name'],
                       workers={config['host'] + ':gpu0,1,2,3': [0,1,2,3],
                                config['host'] + ':gpu4,5,6,7': [4,5,6,7]},
                       task_name='teacher1337 ' + key + ' four-card resource and synthetic isolation once 20261110')
        replacements = [('10.100.34.18-A100', config['host']),
                        ('9350f33af13a448da8339eb7bea52fdf', config['queue']),
                        ('b4848a934ecc4aa6b48a80e6fc8ec602', config['queue8'])]
        gate_text = original.decode()
        for before, after in replacements:
            assert before in gate_text and after not in gate_text
            gate_text = gate_text.replace(before, after)
        reversed_text = gate_text
        for before, after in reversed(replacements):
            reversed_text = reversed_text.replace(after, before)
        assert reversed_text.encode() == original
        assert ast.dump(ast.parse(reversed_text)) == ast.dump(ast.parse(original))
        gate_name = 'frozen_physical_gate_' + key + '.py'
        with (ROOT / gate_name).open('x') as stream:
            stream.write(gate_text)
        module = types.ModuleType('physical_gate_controls_' + key)
        module.__file__ = str(ROOT / gate_name)
        exec(compile(gate_text, gate_name, 'exec'), module.__dict__)
        now = datetime.datetime.now(datetime.timezone.utc)
        worker_ids = list(profile['workers'])
        all8 = config['host'] + ':gpu0,1,2,3,4,5,6,7'
        workers = [dict(id=w, last_activity_time=now.isoformat(), queues=[dict(id=config['queue'])]) for w in worker_ids]
        workers.append(dict(id=all8, last_activity_time=now.isoformat(), queues=[dict(id=config['queue8'])]))
        queues = [dict(id=q, entries=[]) for q in [config['queue'], config['queue8']]]
        assert module.gate(workers, queues, now) == sorted(worker_ids)
        workers[0]['task'] = dict(id='existing-other-half')
        assert module.gate(workers, queues, now) == [worker_ids[1]]
        controls = []
        for case in ['eight_card_overlap', 'four_queue_nonempty', 'eight_queue_nonempty', 'stale_worker',
                     'unexpected_consumer', 'missing_worker', 'both_four_busy']:
            w, q = copy.deepcopy(workers), copy.deepcopy(queues)
            if case == 'eight_card_overlap': w[2]['task'] = dict(id='existing-eight-card-task')
            elif case == 'four_queue_nonempty': q[0]['entries'] = [dict(task='queued')]
            elif case == 'eight_queue_nonempty': q[1]['entries'] = [dict(task='queued')]
            elif case == 'stale_worker': w[1]['last_activity_time'] = (now-datetime.timedelta(seconds=121)).isoformat()
            elif case == 'unexpected_consumer': w.append(dict(id='unexpected:gpu0,1,2,3', queues=[dict(id=config['queue'])]))
            elif case == 'missing_worker': w.pop()
            elif case == 'both_four_busy': w[1]['task'] = dict(id='existing-selected-half')
            try:
                module.gate(w, q, now)
            except AssertionError:
                controls.append(dict(case=case, rejected=True))
            else:
                raise AssertionError(case)
        entry_text = template.replace('__SOURCES_JSON__', repr(sources)).replace('__PROFILE_JSON__', repr(profile))
        assert '__SOURCES_JSON__' not in entry_text and '__PROFILE_JSON__' not in entry_text
        entry = entry_text.encode()
        entry_name = 'four_gpu_route_entry_' + key + '.py'
        compile(entry, entry_name, 'exec')
        with (ROOT / entry_name).open('xb') as stream:
            stream.write(entry)
        plan = dict(profile=profile, entry=entry_name, entry_bytes=len(entry), entry_SHA256=hashlib.sha256(entry).hexdigest(),
            physical_gate=gate_name, physical_gate_SHA256=hashlib.sha256(gate_text.encode()).hexdigest(),
            original_gate_SHA256=ORIGINAL_SHA, routing_only_reverse_equal=True, gate_controls=controls,
            image='gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb',
            queue=config['queue'], queue8=config['queue8'], API='http://10.100.35.118:8008', destination='http://10.100.34.118:8081',
            synthetic_only=True, numerical_execution=False, Task_created=False, automatic_retry=False,
            extra_privileges=False, existing_tasks_modified=False,
            actual_user_instruction='继续完成teacher1337的全部验收，先收口0094并更新合格索引，再推进剩余22个序列。',
            actual_resource_reply='查找clearml上空闲四卡', real_remaining22_execution_requires_index24=True)
        save(ROOT / ('four-gpu-route-plan-' + key + '.json'), plan)
        records.append(dict(profile=key, entry_bytes=len(entry), entry_SHA256=plan['entry_SHA256'],
                            original_gate_preserved_except_host_and_queue_routing=True, two_positive_seven_negative_controls_passed=True))
    save(ROOT / 'free-four-routes-preparation.json', dict(at=datetime.datetime.now().astimezone().isoformat(),
         profiles=records, original_gate_SHA256=ORIGINAL_SHA, no_Task_created=True, no_teacher_data_opened=True))
    print(json.dumps(records))


if __name__ == '__main__':
    main()
