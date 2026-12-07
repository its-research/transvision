"""Read-only independent admission of an explicitly authorized route probe.

Success qualifies only three small input prefixes on the actual worker. It does
not qualify GPU runtime, whole remote inputs, checkpoint, or science results.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IMAGE = 'gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
WORKER = '10.100.34.27-3090:gpu0,1,2,3,4,5,6,7'


def main():
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists(), 'preserve prior admission'
    manifest_bytes = (ROOT / 'input-route-probe-manifest.json').read_bytes()
    binding = json.loads((ROOT / 'input-route-probe-binding.json').read_bytes())
    manifest = json.loads(manifest_bytes)
    assert hashlib.sha256(manifest_bytes).hexdigest() == binding['manifest_sha256']
    source = (ROOT / 'input_route_probe.py').read_bytes()
    assert hashlib.sha256(source).hexdigest() == binding['source_sha256']
    task = Task.get_task(task_id=args.task)
    assert str(task.status) == 'completed'
    data = task.data.to_dict()
    assert data['last_worker'] == WORKER and data['container']['image'] == IMAGE
    assert hashlib.sha256(data['script']['diff'].encode()).hexdigest() == binding['source_sha256']
    params = task.get_parameters()
    assert params['General/transport_probe_manifest'].encode() == manifest_bytes
    assert params['General/transport_probe_manifest_sha256'] == binding['manifest_sha256']
    artifact = task.artifacts['input-route-probe']
    response = requests.get(artifact.url, headers={'Authorization': 'Bearer ' + Session().token},
                            timeout=(10, 20), allow_redirects=False)
    assert response.status_code == 200
    payload = response.content
    assert len(payload) == artifact.size and hashlib.sha256(payload).hexdigest() == artifact.hash
    receipt = json.loads(payload)
    assert receipt['task_id'] == args.task and receipt['actual_worker'] == WORKER
    assert receipt['all_three_input_prefixes_verified'] is True
    assert receipt['scientific_acceptance'] is False and receipt['training_executed'] is False
    assert receipt['gpu_runtime_qualification'] is False
    expected = {(j['input_bundle']['task'], j['input_bundle']['key']): j for j in manifest['jobs']}
    observed = {(r['input_owner'], r['input_key']): r for r in receipt['inputs']}
    assert len(expected) == len(observed) == len(receipt['inputs']) == 3
    assert expected.keys() == observed.keys()
    for key, job in expected.items():
        row = observed[key]
        assert row['bytes_read'] == 4096 and row['prefix_reachable_and_verified'] is True
        assert row['prefix_sha256'] == job['prefix_sha256']
        assert row['registered_sha256'] == job['input_bundle']['sha256']
        assert row['full_remote_input_readback'] is False
    result = dict(kind='registered_probe_source_worker_manifest_and_prefix_readback_v1',
                  task_id=args.task, worker=WORKER, receipt_sha256=artifact.hash,
                  manifest_sha256=binding['manifest_sha256'], source_sha256=binding['source_sha256'],
                  input_prefix_count=3, admitted_scope='bounded input route prefixes only',
                  whole_remote_input_readback=False, gpu_runtime_qualification=False,
                  training_retry_authorized=False, new_task_submitted=False, scientific_acceptance=False)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
