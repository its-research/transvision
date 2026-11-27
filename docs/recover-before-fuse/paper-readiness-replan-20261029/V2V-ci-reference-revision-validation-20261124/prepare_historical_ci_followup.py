"""Build and release the historical readback after the independently verified unit 52 census."""
import argparse
import ast
import base64
import fcntl
import gzip
import io
import json
from pathlib import Path
import sys
import zipfile

from prepare_control_census import (
    BINDINGS_SHA, ClearML, digest, encoded, enqueue_on_idle_four, metadata_for, register_derived_task, ROOT,
    SAMPLE, SAMPLE_SCRIPT, REGISTERED_SAMPLE_SCRIPTS, save_once, WORKER as TRANSPORT_SOURCE,
)
from verify_late_ci_histories import MODULES, RUNTIME_FILES, MANIFEST_SHA

CENSUS = '5cb8d6285a154ebba7526427e210390c'
CENSUS_SCRIPT = '852d99efc3292d802d0da0693741c08c8acd1932518f2d215a48ac7ca4435689'
RESUMED_SHA = '5c5e484f3b494db7197bc7d5fb1cabb843d98dc6ad4b98c7b4ab7fa27b887fab'
FROZEN = ROOT.parents[1] / 'V2V-state-before-filter-optimization-20261027/full-unit4-retry-preparation/local-overlay-source-check-v1'
TASK_RECORD = ROOT / 'historical-ci-followup-task.json'
POOL_IDS = tuple(host + ':' + cards for host in ('ubuntu26-2', '10.100.34.130-5090') for cards in ('gpu0,1,2,3', 'gpu4,5,6,7'))


def source():
    sample = (ROOT / 'clearml_revision_sample_task.py').read_bytes()
    assert digest(sample) == SAMPLE_SCRIPT
    values = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(sample).body if isinstance(n, ast.Assign)}
    previous_zip = base64.b64decode(values['PAYLOAD'], validate=True)
    assert digest(previous_zip) == values['PAYLOAD_SHA256']
    files = {}
    with zipfile.ZipFile(io.BytesIO(previous_zip)) as z:
        assert len(z.namelist()) == len(values['MANIFEST']) and set(z.namelist()) == set(values['MANIFEST'])
        for name, pin in values['MANIFEST'].items():
            data = z.read(name)
            assert len(data) == pin['bytes'] and digest(data) == pin['sha256']
            files[name] = data
    for name, pin in [('historical-runtime-source-bindings.json', BINDINGS_SHA), ('historical-resumed-ci-routes.json', RESUMED_SHA)]:
        files[name] = (ROOT / name).read_bytes()
        assert digest(files[name]) == pin
    bound = json.loads(files['historical-runtime-source-bindings.json'])
    original = bound['registered_bytes_bundle']
    files[original['path']] = (ROOT / original['path']).read_bytes()
    assert digest(files[original['path']]) == original['sha256']
    manifest_bytes = (FROZEN / 'actual-runtime-manifest.json').read_bytes()
    assert digest(manifest_bytes) == MANIFEST_SHA == bound['actual_runtime_manifest_sha256']
    manifest = json.loads(manifest_bytes)['sources']
    for mod in RUNTIME_FILES:
        scientific_path = MODULES / (mod + '.py')
        src = (FROZEN / 'runtime' / scientific_path).read_bytes()
        pin = manifest[str(scientific_path)]
        assert len(src) == pin['bytes'] and digest(src) == pin['sha256']
        path = 'frozen-runtime/' + str(scientific_path)
        assert path not in files or files[path] == src
        files[path] = src
    files['verify_late_ci_histories.py'] = (ROOT / 'verify_late_ci_histories.py').read_bytes()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as out:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, (2026, 11, 24, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o600 << 16
            out.writestr(info, data)
    payload = buffer.getvalue()
    fingerprints = {n: dict(bytes=len(b), sha256=digest(b)) for n, b in sorted(files.items())}
    constants = dict(PACKAGE=base64.b64encode(payload).decode(), PACKAGE_SHA=digest(payload), FILES=fingerprints,
                     CENSUS_TASK=CENSUS, CENSUS_SCRIPT=CENSUS_SCRIPT, SAMPLE_TASK=SAMPLE, POOLS=POOL_IDS,
                     PLAN_SHA=fingerprints['validation-plan.json']['sha256'], WITNESS_SHA=fingerprints['witness.tar.gz']['sha256'])
    helpers = [ast.get_source_segment(TRANSPORT_SOURCE, n) for n in ast.parse(TRANSPORT_SOURCE).body
               if isinstance(n, ast.FunctionDef) and n.name in ('checked_download', 'verify_predecessor')]
    assert len(helpers) == 2
    worker = (ROOT / 'historical_ci_followup_worker.py').read_text()
    body = '\n'.join(k + ' = ' + repr(v) for k, v in constants.items()) + '\n' + '\n\n'.join(helpers) + '\n\n' + worker
    compile(body, 'verify-historical-ci-followup.py', 'exec')
    return body, constants['PACKAGE_SHA']


def json_receipt(client, task, key):
    a = metadata_for(task, key)
    raw = client.read_artifact(a)
    assert len(raw) == a['content_size'] and digest(raw) == a['hash']
    return raw, a


def validate_census(client, parent):
    assert parent['id'] == CENSUS and parent['status'] == 'completed'
    raw, a = json_receipt(client, parent, 'unit52-ci-state-charge-census')
    sample = client.get_task(SAMPLE)
    assert sample['status'] == 'completed' and digest(sample['script']['diff'].encode()) in REGISTERED_SAMPLE_SCRIPTS
    body, sa = json_receipt(client, sample, 'ci-reference-revision-samples')
    sr = json.loads(body)
    assert set(sr['reports']) == {'34', '43'} and all(x['all_nine_means_and_full_covariance_match_QR'] for x in sr['reports'].values())
    assert sr['plan_sha256'] == digest((ROOT / 'validation-plan.json').read_bytes())
    assert sr['witness_sha256'] == json.loads((ROOT/'package-manifest.json').read_bytes())['files']['witness.tar.gz']['sha256']
    report = json.loads(gzip.decompress(raw))
    bound_raw = (ROOT / 'historical-runtime-source-bindings.json').read_bytes()
    assert digest(bound_raw) == BINDINGS_SHA
    row, = [r for r in json.loads(bound_raw)['source_bound_units'] if r['unit'] == 52]
    census = report['census']
    assert census['component_counts_reconciled'] is True and census['unit'] == 52 and census['producer'] == row['task']
    assert census['events'] == row['case']['events'] and census['observations'] == row['case']['expected_original_factor_rows']
    assert census['registered_db'] == row['registered_db'] and report['archive'] == row['archive'] and census['bindings_sha256'] == BINDINGS_SHA
    assert report['sample_task'] == SAMPLE and report['sample_sha256'] == sa['hash']
    return census, row, a['hash'], sa['hash']


def collect(client, task, checked, package_sha):
    census, row, census_sha, sample_sha = checked
    keys = {a['key'] for a in task['execution'].get('artifacts', [])}
    required = {'unit35-original-archive-database-member', 'unit52-ci-late-history-readback'}
    routes = json.loads((ROOT / 'historical-resumed-ci-routes.json').read_bytes())['units']
    original, = [r for r in routes if r['unit'] == 35]
    for key in sorted(keys & required):
        data, art = json_receipt(client, task, key)
        r = json.loads(data)
        assert r['worker'] in POOL_IDS and r['full_unit_acceptance'] is False
        if key.startswith('unit35'):
            assert r['unit'] == 35 and r['archived_and_staged_database_bytes_match'] is True
            assert r['member'] == 'complete-unit-0035/replay/sequence-0.sqlite' and r['original_archive'] == original['original']['partial']
            assert (r['member_bytes'], r['member_sha256']) == (original['original']['staged_database']['bytes'], original['original']['staged_database']['sha256'])
            assert r['member_sha256'] == r['checkpoint_input_sha256'] and r['checkpoint_task'] == original['checkpoint']['task']
            assert r['production_routes_sha256'] == RESUMED_SHA
        else:
            assert r['unit'] == 52 and r['package_sha256'] == package_sha and r['all81_consistency_proven'] is False
            assert (r['census_task'], r['census_sha256'], r['sample_task'], r['sample_sha256']) == (CENSUS, census_sha, SAMPLE, sample_sha)
            assert r['database'] == row['registered_db'] and r['archive'] == row['archive']
            evidence = r['evidence']
            late = census['totals']['late_histories']
            assert evidence['late_histories'] == late and evidence['intermediate_CI_calls'] == census['totals']['late_history_steps'] - late
            assert evidence['numerical_replay_executed'] is (late > 0)
            assert r['requires_recursive_candidate_replay'] is (evidence['nonpositive_intermediates'] > 0)
            if late:
                assert evidence['database'] == row['registered_db'] and evidence['runtime_manifest_sha256'] == MANIFEST_SHA
                assert evidence['census_sha256'] == census_sha and set(evidence['witness_controls']) == {'34', '43'}
            else:
                assert evidence['nonpositive_intermediates'] == 0
        save_once(ROOT / (key + '.json'), data)
        print('read back', task['id'], key, art['hash'])
    if task['status'] == 'completed':
        assert required <= keys


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--register', action='store_true')
    mode.add_argument('--advance', action='store_true')
    args = cli.parse_args()
    program, pack_sha = source()
    pin = digest(program.encode())
    print('package', pack_sha, 'worker', pin)
    if not (args.register or args.advance):
        return
    c = ClearML()
    parent = c.get_task(CENSUS)
    assert parent['parent'] == SAMPLE and digest(parent['script']['diff'].encode()) == CENSUS_SCRIPT
    if args.register:
        name = 'V2V CI revision unit35 original archive and unit52 late histories ' + pin[:12]
        task = register_derived_task(c, parent, name, 'verify-historical-ci-followup.py', program)
        record = dict(task=task['id'], parent=CENSUS, source_sha256=pin, package_sha256=pack_sha, name=name,
                      scope='unit35 original archive member and unit52 independent late histories', formal_acceptance=False)
        save_once(TASK_RECORD, encoded(record))
        print('registered', task['id'], task['status'])
        return
    record = json.loads(TASK_RECORD.read_bytes())
    assert record['parent'] == CENSUS and record['source_sha256'] == pin and record['package_sha256'] == pack_sha
    task = c.get_task(record['task'])
    assert task['script']['diff'] == program and task['parent'] == CENSUS and task['project'] == parent['project']
    if parent['status'] != 'completed':
        assert task['status'] == 'created'
        if parent['status'] in ('failed', 'stopped', 'closed'):
            print('unit52 census ended without a verified result', parent['status'])
        else:
            print('waiting for verified unit52 census', parent['status'])
        return
    checked = validate_census(c, parent)
    if task['status'] != 'created':
        collect(c, task, checked, pack_sha)
        print('task', task['id'], task['status'])
        return
    qid = enqueue_on_idle_four(c, task['id'])
    if qid is None:
        print('waiting for idle admitted worker')
        return
    print('dispatched', task['id'], qid)


if __name__ == '__main__':
    if not __debug__:
        sys.exit('Verification assertions must be enabled')
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()

