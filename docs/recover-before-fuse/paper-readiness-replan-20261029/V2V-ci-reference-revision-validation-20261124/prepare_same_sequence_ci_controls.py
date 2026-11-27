"""Release six historical controls after the two complete CI witnesses pass and collect per-case results."""
import argparse
import ast
import base64
import fcntl
import gzip
import json
from pathlib import Path

from prepare_control_census import (
    BINDINGS_SHA, ClearML, ROOT, SAMPLE, SAMPLE_SCRIPT, REGISTERED_SAMPLE_SCRIPTS, digest, encoded, enqueue_on_idle_four, register_derived_task, save_once,
    source as census_source,
)
from prepare_historical_ci_followup import CENSUS, CENSUS_SCRIPT, json_receipt, source as pilot_source
from same_sequence_ci_worker import verify_control


PILOT = '1fd38dec8c154286a2da5fad4b8a5d7e'
PILOT_SCRIPT = 'f16a3c958b7e3707347c392fd8d85bc8175a886f1c86f43b2e2dfa5917e02a83'
RECURSIVE = '7edb56d6827e4bf2af34e7e8db2c9e1d'
TASK_RECORD = ROOT / 'same-sequence-controls-task.json'
UNITS = (7, 16, 25, 61, 70, 79)


def assignments(program, names):
    return {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(program).body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in names}


def source():
    prior, pack_sha = pilot_source()
    assert digest(prior.encode()) == PILOT_SCRIPT
    required = {'PACKAGE', 'PACKAGE_SHA', 'FILES', 'CENSUS_TASK', 'CENSUS_SCRIPT', 'SAMPLE_TASK',
                'PLAN_SHA', 'WITNESS_SHA', 'POOLS'}
    constants = assignments(prior, required)
    assert set(constants) == required and constants['PACKAGE_SHA'] == pack_sha
    body = census_source()
    assert digest(body.encode()) == CENSUS_SCRIPT
    sha, compressed = assignments(body, {'FILES'})['FILES']['census.py']
    assert sha == digest((ROOT / 'scan_ci_state_charges.py').read_bytes())
    assert sha == digest(gzip.decompress(base64.b64decode(compressed, validate=True)))
    constants.update(CENSUS_CODE=compressed, CENSUS_CODE_SHA=sha, UNITS=UNITS)
    names = {'checked_download', 'verify_predecessor', 'checksum', 'extract_package', 'sqlite_member', 'upload_json'}
    helpers = {n.name: ast.get_source_segment(prior, n) for n in ast.parse(prior).body
               if isinstance(n, ast.FunctionDef) and n.name in names}
    assert set(helpers) == names
    worker = (ROOT / 'same_sequence_ci_worker.py').read_text()
    assert assignments(worker, {'BINDINGS_SHA'}) == {'BINDINGS_SHA': BINDINGS_SHA}
    program = ('import requests\nfrom clearml import Task\nfrom clearml.backend_api.session import Session\n' +
               '\n'.join(f'{k} = {v!r}' for k, v in constants.items()) + '\n\n' +
               '\n\n'.join(helpers.values()) + '\n\n' + worker)
    compile(program, 'verify-same-sequence-ci-controls.py', 'exec')
    return program, pack_sha


def controls():
    raw = (ROOT / 'historical-runtime-source-bindings.json').read_bytes()
    assert digest(raw) == BINDINGS_SHA
    binding = json.loads(raw)
    plan = json.loads((ROOT / 'validation-plan.json').read_bytes())
    assert sorted(set(plan['same_sequence_units']) - {34, 43, 52}) == list(UNITS)
    assert sorted(set(binding['same_sequence_historical_controls']) - {52}) == list(UNITS)
    cases = {r['unit']: r for r in plan['units']}
    rows = {r['unit']: r for r in binding['source_bound_units'] if r['unit'] in UNITS}
    assert sorted(rows) == list(UNITS)
    for u, r in rows.items():
        assert r['actual_manifest']['sha256'] == binding['actual_runtime_manifest_sha256']
        assert all(r['case'][k] == cases[u][k] for k in ('seed', 'sequence_id', 'delay_us', 'events', 'expected_original_factor_rows'))
    return rows


def sample_receipt(client, sample):
    assert sample['id'] == SAMPLE and sample['status'] == 'completed'
    assert digest(sample['script']['diff'].encode()) in REGISTERED_SAMPLE_SCRIPTS
    body, meta = json_receipt(client, sample, 'ci-reference-revision-samples')
    proof = json.loads(body)
    pins = json.loads((ROOT/'package-manifest.json').read_bytes())['files']
    assert proof['scope'] == 'isolated event 000047 witnesses' and set(proof['reports']) == {'34', '43'}
    assert proof['plan_sha256'] == pins['validation-plan.json']['sha256'] and proof['witness_sha256'] == pins['witness.tar.gz']['sha256']
    assert all(row['all_nine_means_and_full_covariance_match_QR'] is True for row in proof['reports'].values())
    assert proof['full_unit_acceptance'] is False and proof['all81_consistency_proven'] is False
    return meta['hash']


def collect(client, task, rows, pack_sha, sample_sha, directory=ROOT):
    keys = {a['key'] for a in task['execution'].get('artifacts', [])}
    finished = []
    for unit, row in rows.items():
        label = f'unit{unit}-ci'
        proof_key, census_key = label + '-late-history-readback', label + '-state-charge-census'
        if proof_key not in keys:
            continue
        assert census_key in keys
        data, census_meta = json_receipt(client, task, census_key)
        evidence, _ = json_receipt(client, task, proof_key)
        wrapper, proof = json.loads(gzip.decompress(data)), json.loads(evidence)
        for doc in (wrapper, proof):
            assert doc['sample_task'] == SAMPLE and doc['sample_sha256'] == sample_sha
            assert doc['census_source_sha256'] == digest((ROOT/'scan_ci_state_charges.py').read_bytes())
            assert doc['archive'] == row['archive']
        assert proof['worker'] == wrapper['worker'] == task['last_worker']
        assert proof['unit'] == unit and proof['producer'] == row['task'] and proof['database'] == row['registered_db']
        assert proof['package_sha256'] == pack_sha and proof['census_sha256'] == census_meta['hash']
        assert proof['full_unit_acceptance'] is False and proof['all81_consistency_proven'] is False
        verify_control(row, wrapper['census'], proof['evidence'], census_meta['hash'])
        assert proof['requires_recursive_candidate_replay'] is (proof['evidence']['nonpositive_intermediates'] > 0)
        save_once(directory / (census_key + '.json.gz'), data)
        save_once(directory / (proof_key + '.json'), evidence)
        finished.append((unit, proof['evidence']['nonpositive_intermediates']))
    if task['status'] == 'completed':
        assert sorted(u for u, _ in finished) == sorted(rows)
    return finished


def extend_pools(src, worker):
    from start_revised_structure_causal import replace_once
    allowed=assignments(src,{'POOLS'})['POOLS']
    assert worker not in allowed
    return replace_once(src,'POOLS = '+repr(allowed),'POOLS = '+repr((*allowed,worker)))


def unchanged_controls(client):
    """Verify the numerical controls and expose the source identity for historical joins."""
    placement=ROOT/'same-sequence-3090-placement.json'
    record=json.loads(TASK_RECORD.read_bytes())
    target=json.loads(placement.read_bytes()) if placement.exists() else record
    task=client.get_task(target['task'])
    if not any(a['key'].endswith('-late-history-readback') for a in task['execution'].get('artifacts',[])):
        return {}
    assert task['status'] in ('in_progress','completed')
    src, pack_sha=source()
    assert digest(src.encode())==record['source_sha256'] and pack_sha==record['package_sha256']
    if placement.exists():
        base=client.get_task(record['task'])
        assert base['status']=='created' and base['script']['diff']==src and base['parent']==PILOT
        assert task['parent']==base['id']==target['parent'] and task['container']['image']==base['container']['image']
        src=extend_pools(src,'10.100.34.27-3090:gpu4,5,6,7')
    else:
        assert task['parent']==PILOT
    assert task['script']['diff']==src and digest(src.encode())==target['source_sha256']
    assert task['last_worker'] in assignments(src,{'POOLS'})['POOLS']
    rows=controls()
    done=collect(client,task,rows,pack_sha,sample_receipt(client,client.get_task(SAMPLE)))
    results={}
    for n,triggers in done:
        if triggers:
            continue
        raw,meta=json_receipt(client,task,f'unit{n}-ci-late-history-readback')
        proof=json.loads(raw)
        e=proof['evidence']
        proof_task = task
        if e['late_histories'] and e['final_states_differing_at_bit_level']!=0:
            if n != 79 or not (ROOT/'unit79-production-host-task.json').exists():
                continue
            from review_unit79_roundoff import verified_repeat
            repeat = verified_repeat(client, task, rows[n], pack_sha, proof, meta['hash'])
            if not repeat:
                continue
            proof_task, meta = repeat
        parsed=json.loads(gzip.decompress((ROOT/f'unit{n}-ci-state-charge-census.json.gz').read_bytes()))['census']
        row=rows[n]
        ident=dict(producer=proof['producer'],database=proof['database'],archive=proof['archive'],
                   production_manifest_sha256=row['actual_manifest']['sha256'],
                   inputs=dict(events=parsed['events'],rows=parsed['observations']))
        results[n]=(ident,proof_task,meta['hash'])
    return results


def include_tested_quartet(client, original):
    """Keep the original placement options and add the admitted 3090 worker."""
    from prepare_control_census import ELIGIBLE_POOLS, metadata_for
    registration=json.loads((ROOT/'revised-3090-admission-task.json').read_bytes())
    probe=client.get_task(registration['task'])
    assert probe['status']=='completed' and probe['container']['image']==original['container']['image']
    assert digest(probe['script']['diff'].encode())==registration['source_sha256']
    art=metadata_for(probe,'semantic-worker-admission')
    data=client.read_artifact(art)
    assert digest(data)==art['hash'] and len(data)==art['content_size']
    admission=json.loads(data)
    worker=admission['worker']
    assert worker==probe['last_worker']=='10.100.34.27-3090:gpu4,5,6,7'
    assert admission['passes_current_worker_space_gate'] and admission['devices']==['NVIDIA GeForce RTX 3090']*4
    src=extend_pools(original['script']['diff'],worker)
    compile(src,original['script']['entry_point'],'exec')
    pin=digest(src.encode())
    task=register_derived_task(client,original,'V2V six same-sequence controls with admitted 3090 '+pin[:14],
                               original['script']['entry_point'],src)
    save_once(ROOT/'same-sequence-3090-placement.json',encoded(dict(task=task['id'],parent=original['id'],
        source_sha256=pin,admission_task=probe['id'],admission_sha256=art['hash'],units=list(UNITS))))
    hosts=dict(ELIGIBLE_POOLS)
    listeners=[w for w in client._api('workers.get_all',{})['workers']
               if any(q['name']=='GPU4-3090' for q in w.get('queues',[]))]
    if {w['id'] for w in listeners if not w.get('task')}=={worker}:
        hosts['GPU4-3090']=worker.split(':')[0]
    return task,hosts


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--register', action='store_true')
    mode.add_argument('--advance', action='store_true')
    cli.add_argument('--include-tested-3090', action='store_true')
    args = cli.parse_args()
    program, pack_sha = source()
    rows = controls()
    pin = digest(program.encode())
    print('source', pin, 'units', list(UNITS), 'events', sum(r['case']['events'] for r in rows.values()), flush=True)
    if not (args.register or args.advance):
        return
    client = ClearML()
    if args.register:
        parent = client.get_task(PILOT)
        assert parent['parent'] == CENSUS and digest(parent['script']['diff'].encode()) == PILOT_SCRIPT
        name = 'V2V CI revision six same-sequence historical controls ' + pin[:12]
        t = register_derived_task(client, parent, name, 'verify-same-sequence-ci-controls.py', program)
        assert t['container']['image'] == parent['container']['image'] and t['script']['requirements'] == parent['script']['requirements']
        save_once(TASK_RECORD, encoded(dict(task=t['id'], parent=PILOT, prerequisite_sample=SAMPLE, units=list(UNITS), source_sha256=pin,
                                            package_sha256=pack_sha, name=name, maximum_concurrent_cases=4,
                                            formal_acceptance=False)))
        print('registered', t['id'], t['status'])
        return
    record = json.loads(TASK_RECORD.read_bytes())
    assert record['parent'] == PILOT and record['prerequisite_sample'] == SAMPLE
    assert record['source_sha256'] == pin and record['units'] == list(UNITS)
    assert record['package_sha256'] == pack_sha
    wanted = {SAMPLE, PILOT, record['task']}
    summaries = {t['id']:t for t in client._api('tasks.get_all', {
        'id': sorted(wanted), 'only_fields':['id', 'status', 'parent', 'project']})['tasks']}
    assert set(summaries) == wanted
    assert summaries[record['task']]['parent'] == PILOT and summaries[PILOT]['parent'] == CENSUS
    assert len({t['project'] for t in summaries.values()}) == 1
    if summaries[SAMPLE]['status'] != 'completed':
        assert summaries[record['task']]['status'] == 'created'
        print('awaiting both sample witnesses', summaries[SAMPLE]['status'])
        return
    parent = client.get_task(PILOT)
    assert parent['parent'] == CENSUS and digest(parent['script']['diff'].encode()) == PILOT_SCRIPT
    task = client.get_task(record['task'])
    assert task['script']['diff'] == program and task['parent'] == PILOT and task['project'] == parent['project']
    sample = client.get_task(SAMPLE)
    assert digest(sample['script']['diff'].encode()) in REGISTERED_SAMPLE_SCRIPTS
    sample_sha = sample_receipt(client, sample)
    hosts = None
    if (ROOT/'same-sequence-3090-placement.json').exists() or (args.include_tested_3090 and task['status']=='created'):
        assert task['status']=='created'
        task,hosts=include_tested_quartet(client,task)
        print('placement',task['id'],task['status'],flush=True)
    if task['status'] != 'created':
        results = collect(client, task, rows, pack_sha, sample_sha)
        print('state', task['id'], task['status'], 'units with readbacks and trigger counts', results)
        return
    # Leave an idle RTX 5090 group available for the 34/43 production-environment study.
    recursive = client.get_task(RECURSIVE)
    pools = {'GPU4-2080ti'} if recursive['status'] == 'created' else None
    queue = enqueue_on_idle_four(client, task['id'], pools, pool_hosts=hosts)
    if queue:
        print('dispatched to', queue)
    else:
        print('awaiting an idle four-card worker')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Receipt checks must be enabled')
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()
