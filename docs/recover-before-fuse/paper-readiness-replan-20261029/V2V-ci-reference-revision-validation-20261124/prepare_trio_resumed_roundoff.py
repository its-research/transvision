"""Bind the final QR roundoff follow-up to the three verified CI receipts."""
import argparse
import ast
from datetime import datetime, timezone
import fcntl
import json

from prepare_a100_5_23_32_35 import assignment
from prepare_compact_charge_trio import ROOT, DIRECTORY, ClearML, constant, digest, encoded, read, receipt, save_once
from prepare_control_census import idle_queue, metadata_for, register_derived_task
from prepare_pair_resumed_roundoff import TEMPLATE, build as indexed_roundoff
from prepare_trio_resumed_ci import RECORD as CI_RECORD, UNITS, verify as verify_ci
from prepare_resumed_ci_reviews import collect_numerical, PREFILTER
from start_revised_structure_causal import replace_once
from v2v_worker_batch import require_batch

HOST = 'ubuntu26-2'
TARGET = HOST + ':gpu4,5,6,7'
QUEUE = 'GPU4-2080ti'
RECORD = ROOT / 'resumed-roundoff-trio-5-23-32.json'
WIDTH = 8
ENTRY = 'resumed_trio_roundoff.py'


def inputs(client):
    registration = json.loads(CI_RECORD.read_bytes())
    parent = read(client, registration['task'])
    verify_ci(client, parent, registration)
    assert parent['status'] == 'completed' and parent['last_worker'] == TARGET
    collect_numerical(client, parent, read(client, registration['charge_task']), registration)
    rows = []
    for n in UNITS:
        key = f'unit{n}-resumed-ci-review'
        report, pin = receipt(client, parent, key)
        manifest = json.loads((ROOT / 'resumed-activation-inputs' / f'unit{n}.json').read_bytes())
        assert report['unit'] == n and report['requires_roundoff_review'] and not report['requires_recursive_replay']
        archive, database = manifest['archive'], manifest['database']
        assert report['archive'] == archive and report['database_sha256'] == database['sha256']
        original = metadata_for(read(client, archive['task']), archive['key'])
        assert (original['hash'], original['content_size']) == (archive['sha256'], archive['bytes'])
        prior = dict(key=key, task=parent['id'], bytes=metadata_for(parent,key)['content_size'], sha256=pin)
        rows.append(dict(unit=n, prior=prior, prior_task=parent['id'], prior_sha=pin,
                         archive=archive, database=database, manifest=PREFILTER,
                         histories=report['late_histories'], steps=report['logical_late_ci_steps'],
                         prior_differing=report['non_bitwise_final_states']))
    return parent, rows


def build(client, rows):
    decision = (ROOT / 'project-acceptance-reference.json').read_text()
    source = indexed_roundoff(read(client, TEMPLATE)['script']['diff'], rows, decision)
    source = replace_once(source, assignment(source,'WORKERS'), f'WORKERS = {[TARGET]!r}')
    worker = constant(source, 'PROGRAM')
    worker = replace_once(worker, 'NPROC=16', f'NPROC={WIDTH}')
    worker = replace_once(worker, '        shard.commit()', "        shard.execute('PRAGMA cache_size=-4096')\n        shard.commit()")
    compile(worker, 'review.py', 'exec')
    source = replace_once(source, assignment(source,'PROGRAM'), f'PROGRAM = {worker!r}')
    resources = (ROOT / 'quartet_resources.py').read_text()
    helper, = [ast.get_source_segment(resources, n) for n in ast.parse(resources).body
               if getattr(n, 'name', None) == 'resources']
    source = replace_once(source, 'def run_group():', 'import os\nfrom pathlib import Path\n\n' + helper + '\n\ndef run_group():')
    source = replace_once(source, '    assert Task.get_task(task_id=task.id).data.last_worker in WORKERS\n    assert len(os.sched_getaffinity(0)) >= len(ROWS)*16',
                          """    import shutil
    worker = Task.get_task(task_id=task.id).data.last_worker
    assert worker in WORKERS and tuple(row['unit'] for row in ROWS) == PARALLEL_UNITS
    response = Session().send_request('workers','get_all',json={})
    response.raise_for_status()
    group = set(worker.rsplit(':gpu',1)[1].split(','))
    for peer in response.json()['data']['workers']:
        if (peer.get('task') or {}).get('id') not in (None,task.id) and peer['id'].startswith(worker.split(':')[0]+':'):
            assert ':gpu' in peer['id'] and group.isdisjoint(peer['id'].rsplit(':gpu',1)[1].split(','))
    cpus, available = resources()
    assert cpus >= len(ROWS)*8 and available >= 24*1024**3
    assert shutil.disk_usage('/clearml_agent_cache').free > 1024**3 + sum(
        r['archive']['bytes']+3*r['database']['bytes'] for r in ROWS)
    print('TRIO_ROUNDOFF_ADMITTED',worker,cpus,available,flush=True)""")
    source = replace_once(source, 'NUMEXPR_NUM_THREADS=\'1\'', "SQLITE_TMPDIR=str(d/'work'),NUMEXPR_NUM_THREADS='1'")
    source = f'PARALLEL_UNITS = {UNITS!r}\n' + source
    compile(source, ENTRY, 'exec')
    require_batch(dict(name='V2V independent QR roundoff 5 23 32', script=dict(diff=source)))
    return source


def readback(client, revision):
    from collect_logged_roundoff import collect
    if not RECORD.exists():
        return {}
    reg = json.loads(RECORD.read_bytes())
    job = read(client, reg['task'])
    if job['status'] != 'completed':
        return {}
    parent, rows = inputs(client)
    assert reg['units'] == rows and job['parent'] == reg['parent'] == parent['id']
    assert job['last_worker'] == TARGET and reg['processes_per_unit'] == WIDTH
    assert job['script']['entry_point'] == ENTRY and job['container']['image'] == parent['container']['image']
    source = job['script']['diff']
    pin = reg['source_sha256']
    assert digest(source.encode()) == pin and (DIRECTORY / f'trio-roundoff-{pin}.py').read_text() == source
    assert constant(source, 'ROWS') == rows and constant(source, 'PARALLEL_UNITS') == UNITS
    stage = constant(source, 'STAGE')
    assert stage['units'] == rows and stage['decision_sha'] == revision
    stage_pin = digest(json.dumps(stage, sort_keys=True).encode())
    results = collect(reg, client, workers=(TARGET,))
    assert set(results) == set(UNITS)
    refs = {}
    for row in rows:
        report, ref = results[row['unit']]
        assert report['program_sha'] == digest(constant(source,'PROGRAM').encode())
        assert report['stage_sha'] == stage_pin and report['reference_sha'] == revision
        assert report['tolerance'] == json.loads(constant(source,'DECISION'))['trace_tolerance']
        assert report['prior_nonbitwise_count_reproduced'] and report['prior_nonbitwise'] == row['prior_differing']
        assert report['formal_acceptance'] is False and report['counts']['evaluated_prefix_steps'] > 0
        assert set(report['peaks']) == {'recursive_frozen_qr_mean','recursive_frozen_qr_covariance',
            'frozen_archive_mean','frozen_archive_covariance','qr_archive_mean','qr_archive_covariance'}
        assert all(0 <= p['fraction_of_tolerance'] <= 1 for p in report['peaks'].values())
        refs[row['unit']] = row['prior'], ref
    return refs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--approved-sha')
    mode.add_argument('--finalize', action='store_true')
    args = p.parse_args()
    client = ClearML()
    if args.finalize:
        from join_216_collect import publish
        from join_resumed_ci_receipts import collect_unchanged_resumed
        revision = digest((ROOT / 'project-acceptance-reference.json').read_bytes())
        joined = collect_unchanged_resumed(client, revision, units=UNITS)
        assert set(joined) == set(UNITS)
        publish(list(joined.values()), revision, receipt_dir=None)
        return
    parent, rows = inputs(client)
    source = build(client, rows)
    pin = digest(source.encode())
    save_once(DIRECTORY / f'trio-roundoff-{pin}.py', source.encode())
    print(json.dumps(dict(bytes=len(source.encode()), sha256=pin, units=UNITS, target=TARGET,
                          prior=parent['id'], histories=sum(r['histories'] for r in rows),
                          steps=sum(r['steps'] for r in rows))), flush=True)
    if args.approved_sha is None:
        return
    assert args.approved_sha == pin
    with (ROOT / 'sample-task-registration.json').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        task = register_derived_task(client,parent,'V2V independent QR roundoff 5 23 32 '+pin[:14],ENTRY,source)
        save_once(RECORD,encoded(dict(task=task['id'],parent=parent['id'],source_sha256=pin,
                  units=rows,processes_per_unit=WIDTH)))
        if task['status']=='created':
            queues = client._api('queues.get_all', {'page_size':200})['queues']
            workers = client._api('workers.get_all', {})['workers']
            queue = idle_queue(queues, workers, datetime.now(timezone.utc), pool_hosts={QUEUE:HOST})
            listeners = {w['id'] for w in workers if not w.get('task') and any(q['id']==queue for q in w['queues'])}
            if queue and listeners=={TARGET}:
                assert client._api('tasks.enqueue',dict(task=task['id'],queue=queue))['queued']==1
                print('queued',task['id'],queue,flush=True)
        print(task['id'],read(client,task['id'])['status'],flush=True)


if __name__=='__main__':
    main()
