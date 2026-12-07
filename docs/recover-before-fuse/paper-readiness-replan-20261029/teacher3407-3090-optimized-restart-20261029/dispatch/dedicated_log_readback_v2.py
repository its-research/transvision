"""Local read-only log transport repair for events.get_task_events HTTP500.

Run the sealed collector/dispatcher with this explicit, recorded log adapter.
No experiment source, release, numerical checker, or authorization is changed.
"""
import collections
import datetime
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import sys

P = Path(__file__).resolve().parent
_PHASE = None


def canonical(row):
    return json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def read_all(api, task, batch=1000, cutoff=None):
    def get(earlier=False, stamp=None, size=batch):
        payload = dict(task=task, batch_size=size, navigate_earlier=earlier, order='asc')
        if stamp is None and earlier and cutoff is not None:
            stamp = cutoff + 1
        if stamp is not None:
            payload['from_timestamp'] = stamp
        data = api('events', 'get_task_log', payload)
        events = data.get('events') or []
        assert data.get('returned', len(events)) == len(events)
        assert all(row['task'] == task and row.get('type', 'log') == 'log' for row in events)
        assert all(a['timestamp'] <= b['timestamp'] for a, b in zip(events, events[1:]))
        return [row for row in events if cutoff is None or row['timestamp'] <= cutoff]
    rows, cursor, pages, size = [], None, 0, batch
    for _ in range(100000):
        page = get(stamp=None if cursor is None else cursor - 1, size=size)
        pages += 1
        if not page:
            break
        if cursor is not None:
            assert page[0]['timestamp'] >= cursor
        last = page[-1]['timestamp']
        complete = [row for row in page if row['timestamp'] < last]
        if complete:
            rows.extend(complete)
            cursor = last
            size = batch
            continue
        # A page containing one timestamp might be cut within that group.
        # A backward query showing an earlier timestamp proves this whole group
        # fits; otherwise grow the request, never discard a boundary occurrence.
        reverse = get(earlier=True, stamp=last + 1, size=size)
        group = [row for row in reverse if row['timestamp'] == last]
        has_earlier = any(row['timestamp'] < last for row in reverse)
        if len(page) >= size or (rows and not has_earlier):
            assert size < 16384, 'Cannot prove completeness of a large same-timestamp group'
            size *= 2
            continue
        assert has_earlier or size == batch, 'Ambiguous server cap for single-timestamp task'
        assert collections.Counter(map(canonical, page)) == collections.Counter(map(canonical, group))
        assert not get(stamp=last), 'Unexpected later logs while closing final timestamp'
        rows.extend(page)
        break
    else:
        raise RuntimeError('Dedicated log page bound reached')
    first, last = get(), get(earlier=True)
    if first:
        edge = first[-1]['timestamp']
        actual = collections.Counter(map(canonical, first))
        covered = collections.Counter(map(canonical, (row for row in rows if row['timestamp'] <= edge)))
        assert not (actual - covered)
        assert collections.Counter(map(canonical, (row for row in first if row['timestamp'] < edge))) == collections.Counter(map(canonical, (row for row in rows if row['timestamp'] < edge)))
        assert rows[0]['timestamp'] == first[0]['timestamp']
    else:
        assert not rows
    if last:
        edge = last[0]['timestamp']
        actual = collections.Counter(map(canonical, last))
        covered = collections.Counter(map(canonical, (row for row in rows if row['timestamp'] >= edge)))
        assert not (actual - covered)
        assert collections.Counter(map(canonical, (row for row in last if row['timestamp'] > edge))) == collections.Counter(map(canonical, (row for row in rows if row['timestamp'] > edge)))
        assert rows[-1]['timestamp'] == last[-1]['timestamp']
    else:
        assert not rows
    assert not rows or not get(stamp=rows[-1]['timestamp'])
    assert all(a['timestamp'] <= b['timestamp'] for a, b in zip(rows, rows[1:]))
    return rows, pages


def scroll_logs(api, task_id, dest, batch_size=1000, max_pages=100000):
    import preserve_registered_and_logs as original
    cutoff = int(datetime.datetime.now().timestamp() * 1000) if _PHASE == 'pre_stop' else None
    rows, pages = read_all(api, task_id, batch_size, cutoff)
    with Path(dest).open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + '\n')
    return dict(events=len(rows), pages=pages, scroll_exhausted=True,
        last_timestamp=rows[-1]['timestamp'] if rows else None, total_cap_not_used=True,
        file=original.ref(dest), complete_up_to_timestamp=cutoff, snapshot_scope='pre_stop_cutoff_then_full_quiescent_post_stop' if cutoff is not None else 'terminal_full_available_logs', actual_method='events.get_task_log_timestamp_groups',
        first_and_last_windows_crosschecked=True, timestamp_boundary_occurrences_preserved=True,
        strict_after_final_timestamp_empty=True, local_readonly_transport_adapter=original.ref(__file__))


def install():
    import preserve_registered_and_logs as original
    original.scroll_logs = scroll_logs
    preserve = original.preserve
    def guarded_preserve(task, api, session, output, phase, required_script_sha=None, required_image=None):
        global _PHASE
        if phase == 'post_stop':
            workers = api('workers', 'get_all', {'last_seen':120})['workers']
            assert not any((w.get('task') or {}).get('id') == task.id for w in workers), 'Wait for predecessor worker release before final post-stop snapshot; resume same stop operation'
        _PHASE = phase
        try:
            return preserve(task, api, session, output, phase, required_script_sha, required_image)
        finally:
            _PHASE = None
    original.preserve = guarded_preserve
    previous = P / 'linux-qualification-artifacts-readonly-api500-preserved'
    fetch = original.fetch
    def reuse(session, spec, dest):
        candidate = previous / Path(dest).name
        alternate = P/'old-task-preservation/before-stop-readonly-race-preserved'/Path(dest).name
        if alternate.is_file() and alternate.stat().st_size == spec['bytes'] and original.sha(alternate) == spec['sha256']:
            candidate = alternate
        if candidate.is_file() and candidate.stat().st_size == spec['bytes'] and original.sha(candidate) == spec['sha256']:
            assert not Path(dest).exists()
            shutil.copy2(candidate, dest)
            value = original.ref(dest)
            assert value['bytes'] == spec['bytes'] and value['sha256'] == spec['sha256']
            return value
        return fetch(session, spec, dest)
    original.fetch = reuse


def main():
    assert len(sys.argv) >= 2 and sys.argv[1] in ('collect', 'replace')
    mode = sys.argv[1]
    if mode == 'collect':
        old = P / 'linux-qualification-artifacts'
        if old.exists() and not (old / 'snapshot-complete.json').exists():
            preserved = P / 'linux-qualification-artifacts-readonly-api500-preserved'
            assert not preserved.exists(), 'Inspect existing partial collection before continuing'
            old.rename(preserved)
    if mode == 'replace':
        old = P/'old-task-preservation/before-stop'
        if old.exists() and not (old/'snapshot-complete.json').exists():
            saved = old.with_name('before-stop-readonly-race-preserved')
            assert not saved.exists(), 'Inspect existing partial snapshot before resuming'
            old.rename(saved)
    install()
    script = P / ('collect_linux_qualification.py' if mode == 'collect' else 'dispatch_once.py')
    sys.argv = [str(script)] if mode == 'collect' else [str(script), 'replace', '--execute']
    runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
