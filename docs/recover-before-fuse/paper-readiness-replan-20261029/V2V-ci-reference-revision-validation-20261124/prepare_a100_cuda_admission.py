"""Qualify one available physical four-A100 group with the original V2V CUDA checks."""
import argparse
import ast
import json

from prepare_control_census import (
    ClearML, ROOT, digest, encoded, enqueue_on_idle_four, metadata_for, register_derived_task, save_once,
)
from prepare_recursive_ci_task import IMAGE, small

PARENT = '480c99c1df0546b9a9c47526fa738cec'
PIN = 'a60bc9183bb8c2b256c4ecc32bee217b975116f824d78d48bf21df3f516a4c6a'
HOST = '10.100.34.18-A100'
RECORD = ROOT/'a100-four-card-cuda-task.json'
RESULT = ROOT/'a100-four-card-cuda-readback.json'


def physical_groups():
    front = json.loads((ROOT.parent.parent/'teacher-a100-numeric-migration-20261026/probe-resource.json').read_bytes())
    back = json.loads((ROOT.parent/'teacher1337-four-A100-route-20261109/resource.json').read_bytes())
    front_ids = [line.split(', ')[1].removeprefix('GPU-') for line in front['gpus'].splitlines() if line]
    back_ids = [row['uuid'].removeprefix('GPU-') for row in back['gpus']]
    assert front['worker'] == HOST+':gpu0,1,2,3' and back['worker'] == HOST+':gpu4,5,6,7'
    assert [row['minor'] for row in back['gpus']] == [4,5,6,7]
    assert len(front_ids) == len(back_ids) == 4 and len(set(front_ids+back_ids)) == 8
    return {front['worker']:front_ids, back['worker']:back_ids}


def program(parent, groups):
    src = parent['script']['diff']
    assert digest(src.encode()) == PIN and parent['container']['image'] == IMAGE
    worker_check = src.index('  assert worker in ')
    process_check = src.index('  processes=subprocess.check_output', worker_check)
    old = src[worker_check:process_check].splitlines()
    assert len(old) == 3 and 'front=set(' in old[1] and 'physical==front' in old[2]
    src = src[:worker_check] + '  expected = '+repr(groups)+'\n  assert worker in expected and physical == set(expected[worker])\n' + src[process_check:]
    changes = [
        ("'RTX 5090' in torch.cuda.get_device_name(i) and torch.cuda.get_device_capability(i)==(12,0)",
         "'A100' in torch.cuda.get_device_name(i) and torch.cuda.get_device_capability(i)==(8,0)"),
        ("tempfile.mkdtemp(prefix='rbf-original-cuda-gate-')",
         "tempfile.mkdtemp(prefix='rbf-original-cuda-gate-',dir='/clearml_agent_cache')"),
    ]
    for old_text,new_text in changes:
        assert src.count(old_text) == 1
        src = src.replace(old_text,new_text)
    # The worker only removes its own newly allocated temporary directory after synchronous uploads.
    anchor = "\nif __name__=='__main__':main()"
    assert src.count(anchor) == 1
    src = src.replace(anchor,"\n finally:\n  import shutil\n  shutil.rmtree(root)\n"+anchor)
    compile(src, 'a100_original_cuda_gate.py', 'exec')
    return src


def advance():
    client = ClearML()
    parent = client.get_task(PARENT)
    groups = physical_groups()
    src = program(parent,groups)
    pin = digest(src.encode())
    name = 'V2V A100 per-card original numeric controls for CI trajectories '+pin[:12]
    task = register_derived_task(client,parent,name,'a100_original_cuda_gate.py',src)
    assert task['container']['image'] == IMAGE and task['script']['requirements'] == parent['script']['requirements']
    save_once(RECORD,encoded(dict(task=task['id'],parent=PARENT,source_sha256=pin,groups=groups)))
    if task['status'] == 'created':
        queue = enqueue_on_idle_four(client,task['id'],pool_hosts={'GPU4-A100':HOST})
        print('dispatched' if queue else 'waiting for idle A100',task['id'],flush=True)
    elif task['status'] == 'completed':
        raw, receipt = small(client,task,'runtime-admission-result')
        doc = json.loads(raw)
        assert doc['CUDA_runtime_admitted'] and not doc['full_replay_accepted']
        expected = set(groups[task['last_worker']])
        assert set(doc['physical_gpu_uuids']) == {r['gpu_uuid'] for r in doc['reports']} == expected
        assert [r['device'] for r in doc['reports']] == list(range(4))
        plan = next(ast.literal_eval(n.value) for n in ast.parse(src).body if isinstance(n,ast.Assign) and n.targets[0].id=='PLAN')
        assert doc['dependency_versions'] == plan['dependency_pins']
        cards = []
        for row in doc['reports']:
            body, ref = small(client,task,'original-row-device-'+str(row['device']))
            result = json.loads(body)
            assert row['sha256'] == ref['sha256'] and result['selected_original_rows_passed'] is True
            assert row['rows'] == sum(len(seed['rows']) for seed in result['seeds']) == 93
            cards.append(ref)
        save_once(RESULT,encoded(dict(worker=task['last_worker'],source_sha256=pin,aggregate=receipt,cards=cards,uuids=sorted(expected))))
        print('qualified',task['last_worker'],len(cards),'cards, 93 rows each',flush=True)
    else:
        print(task['id'],task['status'],task.get('last_worker'),flush=True)


if __name__ == '__main__':
    advance()
