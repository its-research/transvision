"""Read terminal artifacts completely; do not infer full replay acceptance."""
import datetime
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
from urllib.parse import urlsplit

import requests
from clearml import Task
from clearml.backend_api.session import Session

HERE = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--submission', type=Path, default=HERE / 'A100-cache-scorer-submission-20261021.json')
    args = parser.parse_args()
    submission = json.loads(args.submission.read_text())
    task = Task.get_task(task_id=submission['task_id'])
    assert str(task.status) in ('completed', 'failed', 'stopped'), 'Running tasks are preserved'
    recipe = json.loads(task.get_parameters()['General/recipe'])
    assert recipe == submission['recipe']
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == recipe['bootstrap_sha256']
    assert task.artifacts['qualification-plan'].hash == recipe['qualification_plan']['sha256']
    root = Path('/Volumes/Data/test/recover-before-fuse/V2V-A100-cache-scorer-terminal-20261021') / task.id
    root.mkdir(parents=True, exist_ok=True)
    rows = {}
    with requests.Session() as http:
        http.headers.update(Session().add_auth_headers({}))
        for key in ('qualification-outputs', 'qualification-receipt',
                    'independent-prefix-scorer-result', 'qualification-failure'):
            if key not in task.artifacts:
                continue
            item = task.artifacts[key]
            parsed = urlsplit(item.url)
            assert parsed.scheme == 'http' and parsed.netloc in ('10.100.34.118:8081', '10.100.35.118:8081')
            path = root / (key + ('.tar.gz' if key == 'qualification-outputs' else '.json'))
            if not path.exists():
                partial = path.with_name(path.name + '.partial')
                with http.get(item.url, headers={'Accept-Encoding': 'identity'}, stream=True,
                              timeout=(15, 120), allow_redirects=False) as response:
                    response.raise_for_status()
                    assert response.status_code == 200 and response.headers.get('Content-Encoding', 'identity') == 'identity'
                    size = 0
                    with partial.open('xb') as output:
                        for block in response.iter_content(1024**2):
                            size += len(block); assert size <= item.size
                            output.write(block)
                assert partial.stat().st_size == item.size and sha(partial) == item.hash
                partial.rename(path)
            assert path.stat().st_size == item.size and sha(path) == item.hash
            rows[key] = dict(path=str(path), bytes=item.size, sha256=item.hash)
    assert 'qualification-outputs' in rows
    members = {}
    with tarfile.open(rows['qualification-outputs']['path'], 'r|gz') as archive:
        for member in archive:
            assert member.isfile() and member.name not in members
            assert not member.name.startswith('/') and '..' not in Path(member.name).parts
            h = hashlib.sha256(); size = 0
            with archive.extractfile(member) as stream:
                for block in iter(lambda: stream.read(1024**2), b''):
                    h.update(block); size += len(block)
            assert size == member.size
            members[member.name] = dict(bytes=size, sha256=h.hexdigest())
    assert members['plan.json'] == recipe['qualification_plan']
    passed = False
    if str(task.status) == 'completed':
        assert set(rows) == {'qualification-outputs', 'qualification-receipt', 'independent-prefix-scorer-result'}
        for key, name in [('qualification-receipt', 'entry-report.json'),
                          ('independent-prefix-scorer-result', 'independent-prefix-scorer-result.json')]:
            assert members[name]['sha256'] == rows[key]['sha256']
        receipt = json.loads(Path(rows['qualification-receipt']['path']).read_text())
        numeric = json.loads(Path(rows['independent-prefix-scorer-result']['path']).read_text())
        assert receipt['task_id'] == task.id and receipt['completed'] is True
        if 'runtime_dependencies' in recipe:
            witness=receipt['dependency_admission']
            assert witness['versions']==recipe['dependency_pins']
            assert witness['actual_import_sha256']==recipe['dependency_import_sha256']
            assert witness['offline_wheel_SHA_verified'] and witness['pip_interpreter_matches_worker']
            assert witness['CUDA_available'] is True and witness['CUDA_devices']==4
            assert len(receipt['sealed_scoring_imports'])==9
        assert receipt['independent_result_sha256'] == rows['independent-prefix-scorer-result']['sha256']
        assert numeric['prefix_events'] == 108 and numeric['sequences'] == 9 and numeric['delays'] == 3
        assert numeric['atol'] == numeric['rtol'] == 1e-4 and numeric['Torch_imported'] is False
        assert numeric['actual_CUDA_cache_scorer_prefix_numeric_pass'] is True
        assert not numeric['branch_state_accepted'] and not numeric['full_cohort_forward_accepted']
        assert numeric['reference_sha256'] == 'cb86ff0ef14d78f75bc15de78683e7d2888310ae995e6447f70cbf41f15d0cf4'
        cases = numeric['cases']
        assert len(cases) == 27 and len({(r['sequence_id'], r['delay_us']) for r in cases}) == 27
        sequences = {r['sequence_id'] for r in cases}
        assert len(sequences) == 9
        assert {(r['sequence_id'], r['delay_us']) for r in cases} == {
            (sequence, delay) for sequence in sequences for delay in (0, 100000, 200000)}
        assert all(sum(r['rows'] for r in cases if r['rank'] == rank) > 0 for rank in range(4))
        assert sum(r['rows'] for r in cases) == numeric['rows']
        for path, pin in numeric['input_sha256'].items():
            if '/rank-' in path:
                member = 'rank-' + path.split('/rank-', 1)[1]
                assert members[member]['sha256'] == pin
        passed = True
    report = dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  task_id=task.id, status=str(task.status), artifacts=rows, archive_members=members,
                  all_registered_artifact_bytes_read_back=True,
                  actual_CUDA_cache_scorer_prefix_numeric_pass=passed,
                  full_cohort_forward_accepted=False, branch_state_accepted=False,
                  scientific_acceptance=False, automatic_retry_allowed=False)
    (HERE / ('A100-cache-scorer-terminal-readback-' + task.id + '.json')).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'archive_members'}))


if __name__ == '__main__':
    main()
