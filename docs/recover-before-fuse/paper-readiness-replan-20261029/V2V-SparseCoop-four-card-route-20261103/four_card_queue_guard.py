"""Pure scheduling metadata guard. Not physical CUDA/resource admission."""
import datetime

Q4 = 'fba9d89ec29e485a9f35df12dd7639ad'
Q8 = '9f096a047a6c426fae3650186aebd8ff'
WHOLE = 'ubuntu26-2:gpu0,1,2,3,4,5,6,7'
MASKS = {'ubuntu26-2:gpu0,1,2,3': frozenset(range(4)),
         'ubuntu26-2:gpu4,5,6,7': frozenset(range(4,8)), WHOLE: frozenset(range(8))}


def candidates(workers, queues, now):
    if now.tzinfo is None:
        raise ValueError('timezone-aware current observation')
    selected = [worker for worker in workers if worker['id'] in MASKS]
    if len(selected) != 3 or {worker['id'] for worker in selected} != set(MASKS):
        raise ValueError('exact four/four/eight worker inventory')
    for worker in selected:
        at = datetime.datetime.fromisoformat(worker['last_activity_time'])
        if at.tzinfo is None or not 0 <= (now-at).total_seconds() < 90:
            raise ValueError('fresh non-future worker observation required')
    consumers = {worker['id'] for worker in workers
                 if any(queue['id'] == Q4 for queue in worker.get('queues', []))}
    if consumers != set(MASKS)-{WHOLE}:
        raise ValueError('four-card shared queue consumers changed')
    selected_queues = [queue for queue in queues if queue['id'] in (Q4,Q8)]
    if len(selected_queues) != 2 or {queue['id'] for queue in selected_queues} != {Q4,Q8}:
        raise ValueError('both intersecting queues required')
    if any(queue.get('entries') for queue in selected_queues):
        raise ValueError('do not queue behind unknown physical work')
    result = sorted(worker['id'] for worker in selected if worker['id'] != WHOLE
                    and not worker.get('task')
                    and not any(other.get('task') and MASKS[worker['id']] & MASKS[other['id']]
                                for other in selected))
    if not result:
        raise ValueError('no non-overlapping idle four-card candidate')
    return dict(eligible_workers=result, queue_id=Q4, scheduling_observed_at=now.isoformat(),
                shared_queue_can_choose_any_eligible_worker=True,
                actual_GPU_UUIDs_admitted=False, actual_runtime_and_disk_admitted=False,
                task_created=False, task_enqueued=False)
