"""Read back the complete CPU4 control proof; never create or alter remote work."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'V2V-clearml-readbacks-20261124'))
from collect_verified_coverage import ClearML


def main():
    c = ClearML()
    control = json.loads((ROOT / 'control-task.json').read_bytes())
    task = c._api('tasks.get_by_id', {'task': control['task']})['task']
    assert hashlib.sha256(task['script']['diff'].encode()).hexdigest() == control['source_sha256']
    assert task['status'] == 'completed', task['status']
    artifacts = {a['key']: a for a in task['execution'].get('artifacts', [])}
    key = 'cpu4-full-unit0-qualification'
    a = artifacts[key]
    data = c.read_artifact(a)
    assert len(data) == a['content_size'] and hashlib.sha256(data).hexdigest() == a['hash']
    proof = json.loads(data)
    assert proof['kind'] == 'V2V_CPU4_frozen_oracle_full_unit0_qualification_v1'
    assert proof['complete_unit0_parallel_control_passed'] is True
    assert proof['parallel_sources'] == control['parallel_sources']
    result = proof['result']
    assert (result['states'], result['events'], result['predictions']) == (340873, 147, 17544)
    ex = proof['parallel_execution']
    assert ex['workers'] == ex['workers_used'] == len(set(ex['process_ids'])) == 4
    assert ex['rank_coverage_complete'] and ex['per_process_blas_threads_verified']
    (ROOT / 'cpu4-qualification.json').write_bytes(data)
    ref = dict(task=task['id'], key=key, bytes=a['content_size'], sha256=a['hash'])
    (ROOT / 'cpu4-qualification-ref.json').write_text(json.dumps(ref, indent=2) + '\n')
    print(json.dumps(dict(reference=ref, counts={k: result[k] for k in ('states', 'events', 'predictions')},
        wall_seconds=proof['wall_seconds'], processes=ex['process_ids'], max_abs_error=result['max_abs_error'])))


if __name__ == '__main__':
    main()
