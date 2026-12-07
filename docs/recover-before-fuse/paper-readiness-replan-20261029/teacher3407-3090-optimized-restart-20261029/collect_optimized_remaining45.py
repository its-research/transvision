"""Read completed optimized3090 artifacts; validate and join unchanged0087.

This collector never submits, stops, retries, or executes numerical computation.
The original report source families remain distinct through the final join.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
PILOT = BASE / 'teacher3407-full0087-reference-complete-observation-20261028T0935'
PILOT_SHA = 'e9da0d0696c9034ab5cbb06883f5e19c7ce3d8821a1e89c54e9a3aa17a514de3'
PILOT_RECEIPT_SHA = 'be04f5b63d1cb8afdb8a89be5de33ac500c6be0436cba8d007e61a8b702b8873'
BASE_SHA = 'b39feb297d004c178077d46e67f3d3622f9b418c4969c345de71f9caf24a28be'
FILES_HOST = 'http://10.100.34.118:8081/'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4194304), b''):
            h.update(block)
    return h.hexdigest()


def ordinary(path):
    path = Path(path).absolute()
    assert not any(p.is_symlink() for p in (path, *path.parents))
    return path


def read(path, expected):
    path = ordinary(path)
    assert sha(path) == expected
    return json.loads(path.read_bytes())


def save(path, data):
    with ordinary(path).open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


def validate_task(task, submission, release):
    assert str(task.status) == 'completed' and task.id == submission['task_id']
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == release['bootstrap']['sha256']
    assert task.data.to_dict()['container']['image'] == release['frozen_image']
    assert submission['source_sha256'] == release['bootstrap']['sha256']
    assert submission['overlay_sha256'] == release['optimized_overlay']['sha256']
    assert submission['manifest_sha256'] == release['candidate_manifest']['sha256']
    params = task.get_parameters()
    assert params['General/input_sha256'] == BASE_SHA
    assert params['General/optimized_overlay_sha256'] == release['optimized_overlay']['sha256']


def validate_execution(data, orchestration, contract, admission, task_id, release):
    ids = sorted(r['sequence_id'] for r in data['rows'] if r['sequence_id'] != '0087')
    assert len(ids) == len(set(ids)) == 45
    assert orchestration['errors'] == [] and orchestration['failures'] == []
    assert orchestration['completed_report_count'] == 45 and not orchestration['unlaunched']
    assert sorted(r['sequence_id'] for r in orchestration['results']) == ids
    assert contract['task_id'] == task_id
    assert contract['input_manifest_sha256'] == release['candidate_manifest']['sha256']
    assert contract['candidate_overlay_SHA'] == release['optimized_overlay']['sha256']
    assert contract['expected_sequences'] == ids and contract['new_report_count'] == 45
    assert contract['reused_sequence'] == '0087' and contract['reused_report_SHA'] == PILOT_SHA
    assert contract['reused_report_manifest_SHA'] == '22264083779326a8f55960c5f202b7af75efaf48d1a81dc31b6ff73975a675b9'
    assert contract['report_headers_rewritten'] is False and contract['parallel_sequences'] == 8
    assert contract['source_aware_full46_join_still_required'] is True
    assert contract['full46_accepted'] is False and contract['priority_training_admitted'] is False
    assert admission['resource_admission_passed'] is True
    assert admission['input_manifest_sha256'] == release['candidate_manifest']['sha256']
    assert admission['CUDA_disabled'] is True and admission['parallel_sequences'] == 8
    return ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--release-sha256', required=True)
    parser.add_argument('--submission', type=Path, required=True)
    parser.add_argument('--submission-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not sys.flags.optimize
    release = read(args.release, args.release_sha256)
    submission = read(args.submission, args.submission_sha256)
    assert release['sealed_for_execution'] and release['parallel_sequences'] == 8
    assert release['CUDA_disabled'] and not release['automatic_retry']
    data = read(release['candidate_manifest']['path'], release['candidate_manifest']['sha256'])
    assert sha(release['bootstrap']['path']) == release['bootstrap']['sha256']
    out = ordinary(args.output)
    assert out.is_relative_to(BASE)
    out.mkdir(exist_ok=False)
    subprocess.run([sys.executable, '-B', str(HERE / 'join_optimized_source_bound_reports.py'),
                    '--preflight-only', '--output', str(out / 'source-preflight')], check=True)
    import requests
    from clearml import Task
    from clearml.backend_api.session import Session
    task = Task.get_task(task_id=submission['task_id'])
    task.reload()
    validate_task(task, submission, release)
    artifacts = dict(task.artifacts)
    session = Session()
    downloaded = {}
    # Collect every registered artifact, including logs and preservation receipts.
    # A missing or mismatched artifact fails this attempt without an automatic retry.
    for name, artifact in sorted(artifacts.items()):
        assert name and Path(name).name == name and name not in ('.', '..')
        assert artifact.url.startswith(FILES_HOST)
        dest = out / (name + '.artifact')
        with requests.get(artifact.url, headers=session.add_auth_headers({'Accept-Encoding': 'identity'}),
                          stream=True, allow_redirects=False, timeout=(20, 120)) as response:
            assert response.status_code == 200
            response.raw.decode_content = False
            with dest.open('xb') as f:
                for block in iter(lambda: response.raw.read(4194304), b''):
                    f.write(block)
        assert dest.stat().st_size == artifact.size and sha(dest) == artifact.hash
        downloaded[name] = dict(path=str(dest), bytes=artifact.size, sha256=artifact.hash)
    def artifact_json(name):
        spec = downloaded[name]
        return read(spec['path'], spec['sha256'])
    orchestration = artifact_json('orchestration')
    contract = artifact_json('candidate-source-execution-contract')
    admission = artifact_json('resource-admission')
    ids = validate_execution(data, orchestration, contract, admission, task.id, release)
    available = sorted(n.removeprefix('independent-targets-') for n in artifacts if n.startswith('independent-targets-'))
    assert available == ids
    index = artifact_json('report-index')['reports']
    assert len(index) == 45 and sorted(r['sequence_id'] for r in index) == ids
    rows = []
    for sid in ids:
        execution = artifact_json('execution-' + sid)
        assert execution['sequence'] == sid and execution['failure'] is None
        process = artifact_json('process-' + sid)
        assert process['exit_code'] == 0 and process['automatic_retry'] is False
        report = artifact_json('independent-targets-' + sid)
        spec = downloaded['independent-targets-' + sid]
        assert report['sequence_id'] == sid
        indexed = next(r for r in index if r['sequence_id'] == sid)
        assert indexed['path'] == sid + '/independent-targets.json' and indexed['sha256'] == spec['sha256']
        rows.append(dict(sequence_id=sid, path=spec['path'], sha256=spec['sha256']))
    task.reload()
    validate_task(task, submission, release)
    assert set(task.artifacts) == set(artifacts)
    for name, spec in downloaded.items():
        assert task.artifacts[name].hash == spec['sha256'] and task.artifacts[name].size == spec['bytes']
        assert sha(spec['path']) == spec['sha256']
    assert sha(args.release) == args.release_sha256 and sha(args.submission) == args.submission_sha256
    binding = dict(kind='teacher3407_3090_jumps_once_execution_binding_v1',
                   task_id=task.id, task_source_sha256=release['bootstrap']['sha256'],
                   source_overlay_sha256=release['optimized_overlay']['sha256'],
                   manifest_sha256=release['candidate_manifest']['sha256'], input_package_sha256=BASE_SHA,
                   submission_path=str(ordinary(args.submission)), submission_sha256=args.submission_sha256,
                   parallel_sequences=8, CUDA_disabled=True)
    binding_path = out / 'execution-binding.json'
    save(binding_path, binding)
    receipt = out / 'terminal-remaining45-collection.json'
    save(receipt, dict(kind='teacher3407_3090_jumps_once_remaining45_terminal_collection_v1',
                      at=datetime.datetime.now().astimezone().isoformat(),
                      **{k: binding[k] for k in ('task_id', 'task_source_sha256', 'source_overlay_sha256',
                                                'manifest_sha256', 'submission_path', 'submission_sha256')},
                      task_status_snapshot='completed', all_downloaded_SHA_read_back=True,
                      downloaded_artifacts=downloaded, available_registered_sequences=ids,
                      orchestration=orchestration, source_execution_contract=contract,
                      numeric_reexecuted=False, task_mutated=False, report_headers_rewritten=False,
                      full46_accepted=False, priority_training_admitted=False))
    rows = [dict(**r, protocol='3090_jumps_once', collection_receipt_path=str(receipt),
                 collection_receipt_sha256=sha(receipt)) for r in rows]
    rows.append(dict(sequence_id='0087', path=str(PILOT / 'readback/output/independent-targets.json'),
                     sha256=PILOT_SHA, protocol='restored112_payload_cache',
                     collection_receipt_path=str(PILOT / 'complete-pilot0087-readback.json'),
                     collection_receipt_sha256=PILOT_RECEIPT_SHA))
    joined_index = out / 'source-aware46-index.json'
    save(joined_index, dict(reports=rows))
    subprocess.run([sys.executable, '-B', str(HERE / 'join_optimized_source_bound_reports.py'),
                    '--index', str(joined_index), '--index-sha256', sha(joined_index),
                    '--execution-binding', str(binding_path), '--execution-binding-sha256', sha(binding_path),
                    '--output', str(out / 'full46-source-bound-join')], check=True)


if __name__ == '__main__':
    main()
