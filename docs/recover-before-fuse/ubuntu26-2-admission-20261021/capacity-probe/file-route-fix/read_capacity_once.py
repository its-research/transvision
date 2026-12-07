"""One bounded live read; collect a terminal capacity report by registered SHA."""
import datetime
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import requests
from clearml import Task
from clearml.backend_api.session import Session

HERE = Path(__file__).resolve().parent


def main():
    submission = json.loads((HERE/'capacity-submission.json').read_text())
    task = Task.get_task(task_id=submission['task_id'])
    task.reload()
    assert json.loads(task.get_parameters()['General/recipe']) == submission['recipe']
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == submission['recipe']['bootstrap_sha256']
    session = Session()
    response = session.send_request('events', 'get_task_log',
        json={'task': task.id, 'batch_size': 30, 'order': 'desc'})
    response.raise_for_status()
    events = response.json()['data'].get('events', [])
    for event in events:
        event['msg'] = re.sub(r'(?im)^([^\n]*(?:credentials\.[^=]*|access_key|secret_key|token|password|git_pass)\s*=).*$', r'\1 [redacted]', event.get('msg', ''))
    live = dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        task_id=task.id, status=str(task.status), worker=task.data.last_worker,
        artifacts=list(task.artifacts), logs=events,
        full_scorer_resource_admitted=False, scientific_acceptance=False)
    if str(task.status) in {'completed', 'failed', 'stopped'} and 'capacity-report' in task.artifacts:
        item = task.artifacts['capacity-report']
        address = urlsplit(item.url)
        assert address.scheme == 'http' and address.netloc in {'10.100.34.118:8081', '10.100.35.118:8081'}
        with requests.Session() as http:
            http.headers.update(session.add_auth_headers({}))
            response = http.get(item.url, timeout=(15, 120), allow_redirects=False,
                                headers={'Accept-Encoding': 'identity'})
            response.raise_for_status()
            assert response.status_code == 200 and response.headers.get('Content-Encoding', 'identity') == 'identity'
            raw = response.content
        assert len(raw) == item.size and hashlib.sha256(raw).hexdigest() == item.hash
        result = json.loads(raw)
        assert result['task_id'] == task.id and result['formal_scorer_started'] is False
        if str(task.status) == 'completed':
            assert result['completed'] is True and result['source_and_inputs_unchanged'] is True
            assert len(result['ranks']) == 4 and {r['rank'] for r in result['ranks']} == set(range(4))
            spec = submission['recipe']['capacity_spec']
            assert {r['GPU_UUID'] for r in result['ranks']} == set(spec['selected_GPU_UUIDs'])
            for rank in result['ranks']:
                assert rank['rows_per_copy'] == 48000 and rank['retained_copies'] == 3
                assert rank['numeric_qualification'] is False and rank['complete_workload_resource_admitted'] is False
                assert rank['CUDA_allocated_peak'] > 0 and rank['CUDA_reserved_peak'] >= rank['CUDA_allocated_peak']
                assert rank['peak_RSS_bytes'] > 0 and rank['audit_array_bytes'] > 0
        path = HERE/'capacity-report-readback.json'
        if path.exists():
            assert path.read_bytes() == raw
        else:
            with path.open('xb') as output:
                output.write(raw)
        live['report_readback'] = dict(bytes=len(raw), sha256=item.hash,
            report_path=str(path), registered_bytes_verified=True, result=result)
    (HERE/'latest-live.json').write_text(json.dumps(live, indent=2)+'\n')
    summary = {k:v for k,v in live.items() if k not in {'logs', 'report_readback'}}
    summary['latest_log'] = ({**live['logs'][0], 'msg': live['logs'][0].get('msg', '')[-1000:]} if live['logs'] else None)
    if 'report_readback' in live:
        summary['report_readback'] = live['report_readback']
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
