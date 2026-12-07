"""Promote the indexed geometry replay after the three independent readbacks."""
import hashlib
import json
import re

from collect_native_m1 import file_digest
from collect_revised_coverage import CoverageReader
from dispatch_native_geometry import OUT
from dispatch_native_m1_readback import worker_inputs
from dispatch_native_pair_binding import asset
from prepare_control_census import register_derived_task

PROBE = '959ef7597a734b1b948e3e02811bb221'
ORIGINAL = '243d9ea3815040498b75df977450be8b'


def build_program(probe, checkpoints):
    script = probe['script']['diff']
    base = worker_inputs(probe, 'RECORDS')
    script, count = re.subn(r'^RECORDS = .*$', lambda _: f'BASE_RECORDS = {base!r}\nRECORDS = {checkpoints!r}', script, flags=re.M)
    if count != 1:
        raise ValueError('checkpoint binding missing')

    def replace(old, new):
        nonlocal script
        if script.count(old) != 1:
            raise ValueError(f'ambiguous runner anchor: {old}')
        script = script.replace(old, new)

    replace("receipt['committed']==278 and event_id.endswith(':000277')",
            "receipt['committed']==279 and receipt['error'] is None and event_id.endswith(':000278')")
    replace("    migrated_sha=receipt['database_sha256']", """    assert receipt['input_archive_sha256'] == BASE_RECORDS[group]['sha256']
    assert [row['event'] for row in receipt['timings']] == [278]
    assert 0 <= receipt['ci']['fallbacks'] <= receipt['ci']['calls']
    migrated_sha=receipt['database_sha256']""")
    replace("(1337,group*100000,310,278)", "(1337,group*100000,310,279)")
    replace("    timings = []", "    timings = list(receipt['timings'])")
    replace("enumerate(selected[start:start+1],start)", "enumerate(selected[start:],start)")
    replace("    assert committed == 279 and error is None, error", """    if error is None and committed != len(selected):
        error = 'incomplete suffix'
    combined_ci = {key: receipt['ci'][key] + counters[key] for key in ('calls', 'fallbacks')}""")
    replace("sequence=sequence,start=start,committed=committed",
            "sequence=sequence,start=278,resumed_at=start,committed=committed")
    replace("input_archive_sha256=sha(archive),database_sha256=pin,timings=timings,ci=dict(counters),error=error)",
            """input_archive_sha256=BASE_RECORDS[group]['sha256'], resume_archive_sha256=sha(archive),
                database_sha256=pin,timings=timings,ci=combined_ci,error=error)""")
    replace("                print('SUFFIX_STEP',group,ordinal+1,len(selected),flush=True)",
            """                print('SUFFIX_STEP',group,ordinal+1,len(selected),flush=True)
                print('SUFFIX_EVENT_TIMING', json.dumps(dict(group=group,event=ordinal,
                      seconds=timings[-1]['seconds'])), flush=True)""")
    replace("f'parallel-event278-{group}'", "f'member-spans-complete-{group}'")
    compile(script, 'geometry_indexed_tail_worker.py', 'exec')
    return script


def accepted_checkpoints(probe):
    records = {}
    for group in range(3):
        key = f'parallel-event278-{group}'
        record = asset(probe, key)
        archive = OUT/f'{key}-{record["sha256"]}.tar.gz'
        readback = archive.with_suffix('.readback.json')
        if not readback.is_file():
            return None
        report = json.loads(readback.read_bytes())
        if (report['task'] != PROBE or report['group'] != group
                or report['scope'] != 'parallel_event_278'
                or (report['start'], report['committed'], report['total']) != (278, 279, 310)
                or report['error'] is not None or report['archive_sha256'] != record['sha256']
                or report['cpu_budget']['per_cohort'] != 8
                or file_digest(archive) != record['sha256']):
            raise ValueError(f'indexed checkpoint readback differs for group {group}')
        records[group] = record
    return records


def promote(client):
    probe = client._api('tasks.get_by_id', {'task': PROBE})['task']
    if probe['status'] in ('failed', 'stopped'):
        raise ValueError(f'indexed probe {probe["status"]}')
    if probe['status'] != 'completed':
        return None
    checkpoints = accepted_checkpoints(probe)
    if checkpoints is None:
        return None
    script = build_program(probe, checkpoints)
    name = 'V2V geometry indexed final31 ' + hashlib.sha256(script.encode()).hexdigest()[:12]
    task = register_derived_task(client, probe, name, 'geometry_indexed_tail_worker.py', script)
    if task['status'] == 'created':
        workers = client._api('workers.get_all', {})['workers']
        host = [w for w in workers if w['id'].startswith('10.100.34.27-3090:')]
        if any(w.get('task') for w in host if w['id'].endswith('gpu0,1,2,3,4,5,6,7')):
            return None
        if not any(not w.get('task') and len(w['id'].split('gpu')[-1].split(',')) == 4 for w in host):
            return None
        queue, = client._api('queues.get_all', {'name': '^GPU4-3090$'})['queues']
        if queue.get('entries'):
            return None
        client._api('tasks.enqueue', {'task': task['id'], 'queue': queue['id']})
    return task['id']


if __name__ == '__main__':
    print(promote(CoverageReader()))
