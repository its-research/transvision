"""Prepare a sealed submission recipe locally. Never create or enqueue tasks."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    package = json.loads((PARENT / 'A100-complete-scorer-payload-20261021.json').read_text())
    plan_path = Path(package['plan'])
    restore = json.loads((HERE / 'complete-runtime-restore-control.json').read_text())
    assert sha(plan_path) == package['plan_sha256'] == restore['plan_sha256']
    assert restore['all_restored_bytes_verified'] is True
    plan = json.loads(plan_path.read_text())
    assert plan['complete_events'] == 5979 and plan['complete_events_per_delay'] == 1993
    assert plan['world_size'] == 4 and plan['branch_state_execution_authorized'] is False
    bootstrap = HERE / 'bootstrap_complete_scorer.py'
    assert sha(bootstrap) == restore['bootstrap_sha256']
    for filename, member in [('score_complete_cache_CUDA.py', 'score_cache_core.py'),
                             ('verify_complete_cache_CUDA.py', 'verify_cache_scores.py')]:
        assert sha(HERE / filename) == plan['payload_members'][member]['sha256']
    controls = json.loads((HERE / 'complete-event-coverage-controls.json').read_text())
    assert controls['verifier_sha256'] == sha(HERE / 'verify_complete_cache_CUDA.py')
    assert len(controls['controls']) == 6 and all(controls['controls'].values())
    wheels = json.loads((PARENT / 'A100-scorer-runtime-wheel-package-20261021.json').read_text())
    imports = json.loads((PARENT / 'A100-scorer-runtime-wheel-import-pins-20261021.json').read_text())
    assert imports['wheel_archive_sha256'] == wheels['archive']['sha256']
    files = {'qualification-plan': plan_path,
             'cache-archive': Path(plan['cache_archive']['path']),
             'source-metadata': Path(plan['source_metadata_archive']['path']),
             'runtime-dependencies': Path(wheels['archive']['path'])}
    specs = {k: dict(bytes=p.stat().st_size, sha256=sha(p)) for k, p in files.items()}
    for key, expected in [('cache-archive', plan['cache_archive']),
                          ('source-metadata', plan['source_metadata_archive']),
                          ('runtime-dependencies', wheels['archive'])]:
        assert specs[key] == {k: expected[k] for k in ('bytes', 'sha256')}
    recipe = dict(bootstrap_sha256=sha(bootstrap), qualification_plan=specs['qualification-plan'],
                  runtime_dependencies=specs['runtime-dependencies'], dependency_members=wheels['members'],
                  dependency_pins=wheels['dependency_pins'], dependency_import_sha256=imports['dependency_import_sha256'])
    result = dict(scope='seed2027 official_test complete scorer; 5979 events; no tracker',
                  recipe=recipe, upload_files={k: str(p) for k, p in files.items()}, input_assets=specs,
                  bootstrap_path=str(bootstrap), expected_worker='10.100.34.18-A100:gpu4,5,6,7',
                  predecessor_task='36eaa02cf66240819b4d9c85a605be73',
                  pending_launch_conditions=['predecessor completed and terminal readback passed',
                                            'fresh four/eight worker physical intersection check',
                                            'resource admission for complete workload',
                                            'no existing attempt with this plan'],
                  automatic_retry=False, task_created=False, scientific_acceptance=False)
    target = HERE / 'prepared-submission.json'
    if target.exists():
        assert json.loads(target.read_text()) == result
    else:
        target.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(prepared_recipe=str(target), task_created=False)))


if __name__ == '__main__':
    main()
