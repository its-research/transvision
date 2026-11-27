"""Submit a registered four-slot batch once when its physical 3090 group is free."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

from clearml import Task

from build_four_unit_batch import preflight_queue


def verified_slots(batch, task):
    manifests = [p for p in (batch / 'plan.json', batch / 'dependency-preflight.json') if p.is_file()]
    if len(manifests) != 1:
        raise ValueError(f'Expected one four-slot manifest in {batch}')
    plan = json.loads(manifests[0].read_bytes())
    worker = (batch / 'worker.py').read_bytes()
    assert hashlib.sha256(worker).hexdigest() == plan['worker_sha256']
    assert task.data.script.diff.encode() == worker
    base = Task.get_task(task_id='738d5b9b1f264f4aa9041abbf1e014c1')
    assert task.parent == base.id and task.get_base_docker() == base.get_base_docker()
    slots = plan['inputs'] if manifests[0].name == 'plan.json' else plan['slots']
    assert set(slots) in ({'5', '23', '32', '77'}, {'35', '50', '59', '68'}, {'14', '41', '43', '53'})
    assert len({s['draft_id'] for s in slots.values()}) == 4
    return slots


def available_workers(slots):
    if '43' not in slots:
        return preflight_queue(slots)
    # 14 reuses a verified checkpoint in isolation. 43 observes an existing failed transaction.
    # Only 41 and 53 have individual drafts for the same experiment as their new slots.
    idle = preflight_queue({key: slots[key] for key in ('41', '53')})
    if idle:
        for key in ('14', '43'):
            source = slots[key]
            original = Task.get_task(task_id=source['draft_id'])
            assert hashlib.sha256(original.data.script.diff.encode()).hexdigest() == source['draft_sha256']
            assert str(original.status) in source['allowed_states']
    return idle


def check_or_submit(work, batch, task_id, submit):
    # Share the lock used by the earlier single-job dispatcher on the same host.
    with (work / 'dispatch-verified-next-v2v.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        task = Task.get_task(task_id=task_id)
        slots = verified_slots(batch, task)
        indexed = json.loads((work / 'current-source-aware-coverage.json').read_bytes())['qualified_unit_ids']
        already_qualified = sorted(set(map(int, slots)) & set(indexed))
        counts = {name: Task.get_num_enqueued_tasks(queue_name=name) for name in ('GPU4-3090', 'GPU8-3090')}
        idle = available_workers(slots) if str(task.status) == 'created' and not already_qualified else []
        if submit and idle and not any(counts.values()):
            task.reload()
            if (str(task.status) == 'created' and available_workers(slots)
                    and all(Task.get_num_enqueued_tasks(queue_name=q) == 0 for q in counts)):
                Task.enqueue(task, queue_name='GPU4-3090')
                task.reload()
        return dict(task_id=task.id, units=sorted(map(int, slots)), status=str(task.status),
                    idle_workers=idle, queued_before_dispatch=counts, already_qualified=already_qualified)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('batch', type=Path)
    parser.add_argument('task_id')
    parser.add_argument('--submit-if-idle', action='store_true')
    args = parser.parse_args()
    print(json.dumps(check_or_submit(args.work, args.batch, args.task_id, args.submit_if_idle)), flush=True)
