"""Place newly registered historical checks on either admitted RTX 3090 quartet."""
import json
from prepare_control_census import digest, metadata_for
from rolling_direct_ci import POOL_WORKERS
from start_revised_raw_factors import POOLS
from start_revised_structure_causal import replace_once


def checked_program(source, workers=None):
    if workers is None:
        workers = tuple(host + ':' + cards for host in POOLS.values()
                        for cards in ('gpu0,1,2,3', 'gpu4,5,6,7'))
    guard = 'assert worker in ' + repr(workers) + ' and not sys.flags.optimize'
    probe = """import json, torch
assert torch.cuda.device_count() == 4
names = [torch.cuda.get_device_name(i) for i in range(4)]
assert all('3090' in name for name in names)
assert all(torch.ones(1, device=f'cuda:{i}').item() == 1 for i in range(4))
print(json.dumps(names))"""
    new_guard = guard.replace(repr(workers), repr(workers + POOL_WORKERS))
    source = replace_once(source, guard, new_guard + f"""
    if worker in {POOL_WORKERS!r}:
        import subprocess as probe_process
        assert Task.get_task(task_id=task.id).data.last_worker == worker
        names = json.loads(probe_process.check_output([sys.executable, '-c', {probe!r}], text=True))
        assert task.upload_artifact('four-device-container-check',
            dict(worker=worker, devices=names, cuda_checks=4), wait_on_upload=True)""")
    compile(source, 'historical_check.py', 'exec')
    return source


def verify_worker(client, task, registration):
    if 'tested_3090_groups' not in registration:
        return
    assert registration['tested_3090_groups'] == list(POOL_WORKERS)
    worker = task['last_worker']
    if worker in POOL_WORKERS:
        art = metadata_for(task, 'four-device-container-check')
        raw = client.read_artifact(art)
        assert len(raw) == art['content_size'] and digest(raw) == art['hash']
        check = json.loads(raw)
        assert check['worker'] == worker and check['cuda_checks'] == 4
        assert len(check['devices']) == 4 and all('3090' in name for name in check['devices'])
    else:
        assert worker in {host + ':' + cards for host in POOLS.values()
                          for cards in ('gpu0,1,2,3', 'gpu4,5,6,7')}
