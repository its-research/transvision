"""Explicit, journaled ClearML cutover for the user-authorized CPU4 checks.

Preparing creates reviewable replacement tasks. Each later action is separate;
no loop, automatic retry, goal resume, or mutation of unrelated work exists.
"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse
import hashlib
import json
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'V2V-clearml-readbacks-20261124'))
from collect_verified_coverage import ClearML
from production_entry import CONTROL_TASK, CONTROL_ARTIFACT, CONTROL_WORKER_SHA, validate_control

GROUPS = {
    'pair': dict(parent='28732877488d49f1826393189f893987', original='original-pair.py',
                 queue='5a84454c072349069e7b61af38637c6d', worker='10.100.34.130-5090:gpu0,1,2,3', units=[14, 41]),
    '5090': dict(parent='663ee16c68c6493c8ba58ba3a5a986ac', original='original-worker.py',
                 queue='5a84454c072349069e7b61af38637c6d', worker='10.100.34.130-5090:gpu4,5,6,7', units=[50, 59, 68]),
    'a100': dict(parent='14924d7edee047239564758315bda397', original='original-a100.py',
                 queue='9350f33af13a448da8339eb7bea52fdf', worker='10.100.34.18-A100:gpu0,1,2,3', units=[5, 23, 32, 77]),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def live(c, tid):
    return c._api('tasks.get_by_id', {'task': tid})['task']


def journal(action, **data):
    with (ROOT / 'cutover-journal.jsonl').open('a') as f:
        f.write(json.dumps(dict(at=now(), action=action, **data), ensure_ascii=False) + '\n')


def qualified(c):
    ref = json.loads((ROOT / 'cpu4-qualification-ref.json').read_bytes())
    assert ref['task'] == CONTROL_TASK and ref['key'] == CONTROL_ARTIFACT
    body = (ROOT / 'cpu4-qualification.json').read_bytes()
    assert len(body) == ref['bytes'] and digest(body) == ref['sha256']
    t = live(c, ref['task'])
    assert t['status'] == 'completed'
    assert digest(t['script']['diff'].encode()) == CONTROL_WORKER_SHA
    a, = [a for a in t['execution']['artifacts'] if a['key'] == ref['key']]
    assert (a['hash'], a['content_size']) == (ref['sha256'], ref['bytes'])
    assert c.read_artifact(a) == body
    proof = json.loads(body)
    inspector = ROOT.parent / 'V2V-unit6-Linux-independent-route-candidate-20261101/runtime_readonly.py'
    validate_control(proof, digest(inspector.read_bytes()))
    for name, pin in proof['parallel_sources'].items():
        assert Path(name).name == name and digest((ROOT / name).read_bytes()) == pin
    return ref


def ensure_no_new_receipt(parent, units):
    keys = {a['key'] for a in parent['execution'].get('artifacts', [])}
    newly_ready = [n for n in units if f'unit{n}-independent-fresh_state' in keys]
    assert not newly_ready, ('Retain these completed checks; rebuild excluding them', newly_ready)


def prepare(c):
    ref = qualified(c)
    build = json.loads((ROOT / 'cpu4-batches.json').read_bytes())
    batches = build['batches']
    if isinstance(batches, dict):
        batches = list(batches.values())
    records = []
    for label, group in GROUPS.items():
        item, = [b for b in batches if b['parent'] == group['parent']]
        assert item['units'] == group['units']
        script_path = Path(item['script'])
        if not script_path.is_absolute():
            script_path = ROOT / script_path
        assert script_path.parent == ROOT
        script_name = script_path.name
        source = (ROOT / script_name).read_text()
        pin = digest(source.encode())
        assert pin == item['source_sha256']
        compile(source, script_name, 'exec')
        parent = live(c, group['parent'])
        old_pin = digest((ROOT / group['original']).read_bytes())
        assert digest(parent['script']['diff'].encode()) == old_pin
        ensure_no_new_receipt(parent, group['units'])
        name = f'V2V CPU4 independent units {"-".join(map(str, group["units"]))} {pin[:14]}'
        existing = c._api('tasks.get_all', dict(project=[parent['project']], name='^' + re.escape(name) + '$',
                                              only_fields=['id', 'status']))['tasks']
        assert len(existing) <= 1
        tid = existing[0]['id'] if existing else c._api('tasks.clone', dict(task=parent['id'], new_task_name=name,
                                                                         new_task_parent=parent['id']))['id']
        current = live(c, tid)
        assert current['status'] == 'created', (tid, current['status'])
        script = dict(parent['script'], entry_point=script_name, diff=source)
        c._api('tasks.edit', dict(task=tid, script=script, container=parent['container'],
            tags=['V2V', 'CPU4', 'independent-acceptance', 'frozen-oracle'],
            comment='User-authorized CPU multicore replacement. Four CPU processes per unit, original numeric oracle and tolerance. Global goal remains paused.'))
        current = live(c, tid)
        assert current['script'] == script and current['container'] == parent['container']
        record = dict(group, label=label, task=tid, script=script_name, source_sha256=pin,
                      original_source_sha256=old_pin, qualification_ref=ref,
                      original_artifact_keys=[a['key'] for a in parent['execution'].get('artifacts', [])])
        records.append(record)
        journal('prepared', **record)
        print('CPU4_REPLACEMENT_PREPARED', json.dumps({k: record[k] for k in ('label', 'task', 'parent', 'units', 'worker')}), flush=True)
    (ROOT / 'cutover-tasks.json').write_text(json.dumps(dict(at=now(), goal_remains_paused=True, batches=records), indent=2) + '\n')


def selected(c, label):
    qualified(c)
    records = json.loads((ROOT / 'cutover-tasks.json').read_bytes())['batches']
    r, = [v for v in records if v['label'] == label]
    assert all(r[key] == value for key, value in GROUPS[label].items())
    new = live(c, r['task'])
    assert digest(new['script']['diff'].encode()) == r['source_sha256']
    old = live(c, r['parent'])
    assert digest(old['script']['diff'].encode()) == r['original_source_sha256']
    return r, old, new


def enqueue(c, label):
    r, old, new = selected(c, label)
    assert new['status'] == 'created', (new['id'], new['status'])
    if label != 'pair':
        assert old['status'] == 'stopped', old['status']
    ensure_no_new_receipt(old, r['units'])
    assert not c._api('queues.get_by_id', {'queue': r['queue']})['queue'].get('entries')
    workers = c._api('workers.get_all', {})['workers']
    listeners = [w for w in workers if any(q['id'] == r['queue'] for q in w.get('queues', []))]
    idle = [w['id'] for w in listeners if not w.get('task')]
    assert idle == [r['worker']], ('Unexpected idle listeners', idle, r['worker'])
    assert c._api('tasks.enqueue', dict(task=r['task'], queue=r['queue']))['queued'] == 1
    journal('enqueued', label=label, task=r['task'], parent=r['parent'], worker=r['worker'])
    print('CPU4_REPLACEMENT_QUEUED', r['label'], r['task'], flush=True)


def started_from_logs(c, r):
    current = live(c, r['task'])
    assert current['status'] == 'in_progress' and current['last_worker'] == r['worker']
    assert digest(current['script']['diff'].encode()) == r['source_sha256']
    events = c._api('events.get_task_log', dict(task=r['task'], batch_size=10000,
                                              navigate_earlier=True, order='asc'))['events']
    units = {n: {} for n in r['units']}
    for event in events:
        for line in event['msg'].splitlines():
            if not line.startswith('CPU4_UNIT_PROGRESS '):
                continue
            try:
                envelope = json.loads(line.partition(' ')[2])
            except ValueError:
                # Console event chunks can end mid-line. Only complete records
                # can establish actual child process identity.
                continue
            if envelope['kind'] != 'fresh_state' or envelope['unit'] not in units:
                continue
            try:
                data = json.loads(envelope['line'])
            except ValueError:
                continue
            progress = data.get('progress', {})
            if progress.get('kind') in ('fresh_state_shard_started', 'fresh_state_shard_progress'):
                units[envelope['unit']][progress['rank']] = progress
    evidence = dict(task=r['task'], worker=r['worker'], observed_at=now(), source_sha256=r['source_sha256'], units={})
    for unit, ranks in units.items():
        assert set(ranks) == {0, 1, 2, 3}, (unit, list(ranks))
        pids = [ranks[rank]['pid'] for rank in range(4)]
        assert len(set(pids)) == 4
        evidence['units'][str(unit)] = dict(pids=pids, ranks=ranks)
    (ROOT / ('cutover-started-' + r['label'] + '.json')).write_text(json.dumps(evidence, indent=2) + '\n')
    return evidence


def stop_original(c, label, started_evidence):
    r, old, new = selected(c, label)
    assert old['status'] == 'in_progress', (old['id'], old['status'])
    ensure_no_new_receipt(old, r['units'])
    if label == 'pair':
        started_from_logs(c, r)
    else:
        assert new['status'] == 'created'
        assert not c._api('queues.get_by_id', {'queue': r['queue']})['queue'].get('entries')
        workers = c._api('workers.get_all', {})['workers']
        target, = [w for w in workers if w['id'] == r['worker']]
        assert target.get('task', {}).get('id') == old['id']
        listeners = [w for w in workers if any(q['id'] == r['queue'] for q in w.get('queues', []))]
        assert all(w.get('task') for w in listeners), 'Unexpected idle listener before cutover'
    journal('stop_requested', label=label, original=old['id'], replacement=new['id'],
            retained_artifact_keys=[a['key'] for a in old['execution'].get('artifacts', [])])
    response = c._api('tasks.stop', {'task': old['id']})
    print('CPU4_ORIGINAL_STOP_REQUESTED', label, old['id'], json.dumps(response), flush=True)


def main():
    if sys.flags.optimize or not __debug__:
        raise RuntimeError('Cutover requires enabled verification assertions')
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['prepare', 'enqueue', 'stop-original', 'confirm-started'])
    p.add_argument('--group', choices=list(GROUPS))
    p.add_argument('--started-evidence')
    args = p.parse_args()
    c = ClearML()
    if args.action == 'prepare':
        prepare(c)
    elif args.action == 'enqueue':
        assert args.group
        enqueue(c, args.group)
    elif args.action == 'confirm-started':
        assert args.group
        r, _, _ = selected(c, args.group)
        evidence = started_from_logs(c, r)
        print('CPU4_UNITS_STARTED', json.dumps({n: row['pids'] for n, row in evidence['units'].items()}))
    else:
        assert args.group
        stop_original(c, args.group, args.started_evidence)


if __name__ == '__main__':
    main()
