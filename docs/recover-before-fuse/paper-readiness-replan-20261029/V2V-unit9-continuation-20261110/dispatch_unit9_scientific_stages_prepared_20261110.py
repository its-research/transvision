"""Prepared two-stage single-attempt dispatcher. No grant, no Task creation."""
from pathlib import Path
import argparse, hashlib, json, datetime, copy, os
R = Path(__file__).resolve().parent
PRODUCTION_SHA = '301ba9b11546f92eadcda9cfed4670a204789c3b305a32f0ecdd1a4c6abaa9dd'
INDEPENDENT_SHA = 'b110ade9d7460cdda2f02be35b740d3dade7b8561727dcd0a8587b492da9537c'
PACKAGE_SHA = '8bcf47657718e3d323146e8694acef6724e7c215c46bd86b4696caec2e1ae60d'
PREFLIGHT = '12e5a29665434234883c957f6e2b4a46'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def check_grant(g):
    assert g['approved'] is True and g['explicit_user_reply']
    assert g['scope'] == 'V2V-unit9-first-production-and-six-checks-once'
    assert g['unit_index'] == 9 and g['events'] == 147 and (g['factor_rows'] == 12189)
    assert g['production_entry_SHA256'] == PRODUCTION_SHA and g['independent_entry_SHA256'] == INDEPENDENT_SHA
    assert g['package_SHA256'] == PACKAGE_SHA
    assert g['semantic_ATOL_RTOL'] == [1e-08, 1e-08] and g['factor_ATOL_RTOL'] == [0.0001, 0.0001]
    assert type(g['production_attempts']) is int and type(g['independent_attempts']) is int
    assert g['production_attempts'] == g['independent_attempts'] == 1 and g['automatic_retry'] is False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['production', 'independent'], required=True)
    ap.add_argument('--grant', type=Path, required=True)
    ap.add_argument('--grant-SHA256', required=True)
    a = ap.parse_args()
    assert sha(a.grant) == a.grant_SHA256
    grant = json.loads(a.grant.read_bytes())
    check_grant(grant)
    os.environ['CLEARML_FILES_HOST'] = 'http://10.100.34.118:8081'
    os.environ['CLEARML_CACHE_DIR'] = str(R / 'scientific-dispatch-cache')
    from clearml import Task
    from clearml.backend_api.session.client import APIClient
    from clearml.backend_api.session import Session
    assert Session.get_api_server_host() == 'http://10.100.35.118:8008' and Session.get_files_server_host() == 'http://10.100.34.118:8081'
    pre = Task.get_task(task_id=PREFLIGHT)
    assert str(pre.status) == 'completed' and pre.data.to_dict().get('last_worker') == 'ubuntu26-2:gpu4,5,6,7'
    assert hashlib.sha256(pre.data.script.diff.encode()).hexdigest() == 'e214040243d1ffce1b90453895aa99de2adc661a0e427809dc2e281c6847cd69'
    asset = pre.artifacts['unit9-namespace-preflight']
    assert asset.hash == '891f1143cabc62ea546aa1b3ffcfaf7d93ccc28bca6f26ff66eddf7a5463c28b' and asset.size == 1129
    path = R / 'unit9-namespace-service-identity-fix-readback-once/namespace-preflight-report.json'
    assert path and sha(path) == asset.hash and (Path(path).stat().st_size == asset.size)
    d = json.loads(Path(path).read_bytes())
    assert d['task_id'] == PREFLIGHT and d['package_SHA256'] == PACKAGE_SHA and (d['complete_original_namespace_and_candidate_source_gate_passed'] is True)
    assert d['unit_index'] == 9 and d['events'] == 147 and (d['factor_rows'] == 12189) and (d['model_or_numeric_oracle_executed'] is False)
    pub = json.loads((R / 'unit9-package-publication.json').read_bytes())
    assert pub['full_SHA_readback'] is True and pub['package_SHA256'] == PACKAGE_SHA
    client = APIClient()

    def resources():
        w = {x.id: x.to_dict() for x in client.workers.get_all().response}
        listeners = {key for key, value in w.items() if any((q.get('name') == 'GPU4-2080ti' for q in value.get('queues', [])))}
        assert listeners == {'ubuntu26-2:gpu0,1,2,3', 'ubuntu26-2:gpu4,5,6,7'}
        for worker_id in listeners:
            queue = next((q for q in w[worker_id]['queues'] if q.get('name') == 'GPU4-2080ti'))
            assert type(queue.get('num_tasks')) is int and queue['num_tasks'] == 0, 'Hold: existing queued tasks'
        assert 0 <= (datetime.datetime.now(datetime.timezone.utc) - w['ubuntu26-2:gpu0,1,2,3,4,5,6,7']['last_activity_time']).total_seconds() < 120
        assert not w['ubuntu26-2:gpu0,1,2,3,4,5,6,7'].get('task')
        eligible = []
        for worker_id in sorted(listeners):
            worker = w[worker_id]
            stamp = worker['last_activity_time']
            assert 0 <= (datetime.datetime.now(datetime.timezone.utc) - stamp).total_seconds() < 120
            if not worker.get('task'):
                eligible.append(worker)
        assert eligible, 'Hold: no idle four-card group'
        return eligible
    resources()
    c = json.loads((R / 'bound-helper-candidate/unit9-source-bound-execution-contract-prepared.json').read_bytes())
    if a.stage == 'production':
        parent = Task.get_task(task_id='d0951c264a2e4e20a41c3284757eaea8')
        file = R / 'unit9-native-production-root-unsubmitted-candidate.py'
        expected = PRODUCTION_SHA
        params = {'General/explicit_scientific_grant_SHA256': sha(a.grant)}
    else:
        sub = json.loads((R / 'unit9-production-submission.json').read_bytes())
        producer = Task.get_task(task_id=sub['task_id'])
        producer.reload()
        assert str(producer.status) == 'completed' and hashlib.sha256(producer.data.script.diff.encode()).hexdigest() == PRODUCTION_SHA
        assert {'complete-unit-archive', 'complete-unit-seal', 'complete-unit-result', 'actual-production-runtime-manifest'} <= set(producer.artifacts)
        parent = Task.get_task(task_id='ae186234c75d4dc19cbd65964cb958ee')
        file = R / 'unit9_complete_independent_task_prepared_20261110.py'
        expected = INDEPENDENT_SHA
        execution_grant = dict(grant, producer_task_id=producer.id, attempts=1, contract_SHA256=sha(R / 'bound-helper-candidate/unit9-source-bound-execution-contract-prepared.json'), source_manifest_SHA256=c['source_manifest_sha256'], pipeline_entry_SHA256='2ad0d2fd7d04f1304cf2ff5d993c6b5af328dc52f55ddd3c814b67fa4a67f7e4')
        params = {'General/scientific_grant_json': json.dumps(execution_grant), 'General/producer_submission_json': json.dumps(sub), 'General/package_publication_task': pub['task_id']}
    assert str(parent.status) == 'completed' and sha(file) == expected
    claim = R / ('unit9-' + a.stage + '-dispatch.once.json')
    with claim.open('x') as f:
        json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(), grant_SHA256=sha(a.grant), automatic_retry=False), f)
    task = Task.clone(source_task=parent, name='V2V unit9 ' + a.stage + ' original147events approved once 20261110')
    record = R / ('unit9-' + a.stage + '-submission.json')
    state = dict(at=datetime.datetime.now().astimezone().isoformat(), task_id=task.id, unit_index=9, source_sha256=expected, stage='created', automatic_retry=False)

    def save():
        record.write_text(json.dumps(state, indent=2) + '\n')
    save()
    try:
        script = copy.deepcopy(parent.data.script.to_dict())
        script.update(repository='', entry_point=file.name, working_dir='.', diff=file.read_text())
        response = task.session.send_request('tasks', 'edit', json=dict(task=task.id, script=script))
        response.raise_for_status()
        assert response.json()['meta']['result_code'] == 200
        task.set_parameters(params)
        task.output_uri = 'http://10.100.34.118:8081'
        task.reload()
        assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == expected and task.data.container == parent.data.container
        resources()
        state['stage'] = 'enqueue_requested'
        save()
        Task.enqueue(task, queue_name='GPU4-2080ti')
        task.reload()
        state.update(stage=a.stage, status=str(task.status))
        save()
        print(json.dumps(state))
    except BaseException:
        state.update(failed=True, automatic_retry=False)
        save()
        raise
if __name__ == '__main__':
    main()
