"""Bind saved legacy quartets to unchanged independent SDK observations.

This is a transport component, not a replacement for the original30 checker,
completed45 collection or full46 six-scope acceptance. Linux only; no Task action.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

TASK = '18abed2123c14d63ac411ec7ea6ba611'
PREFIXES = ('execution', 'independent-targets', 'process', 'log')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def observation(value, expected_task, expected_worker):
    assert value['kind'] == 'legacy_teacher_independent_registration_snapshot_v1'
    assert value['task_id'] == expected_task == TASK
    assert value['worker_id'] == expected_worker and expected_worker
    assert value['task_status'] in ('in_progress', 'stopped', 'completed')
    assert value['producer_report_used_as_platform_observation'] is False
    assert type(value['observed_epoch']) in (int, float)
    assert math.isfinite(value['observed_epoch']) and value['observed_epoch'] > 0
    return value['artifacts']


def validate(records, root, before, after, expected_worker):
    """Recheck saved bytes and child success without claiming whole-Task success.

    The caller must obtain both observations directly from the SDK and preserve
    their source. This function cannot authenticate caller-supplied JSON alone.
    """
    assert sys.platform == 'linux' and not sys.flags.optimize
    root = Path(root).absolute()
    assert root.is_dir() and not any(p.is_symlink() for p in (root, *root.parents))
    first = observation(before, TASK, expected_worker)
    last = observation(after, TASK, expected_worker)
    assert after['observed_epoch'] >= before['observed_epoch']
    ids = [row['sequence_id'] for row in records]
    assert 0 < len(ids) <= 45 and len(ids) == len(set(ids))
    assert all(type(sid) is str and len(sid) == 4 and sid.isascii() and sid.isdigit()
               and sid != '0087' for sid in ids)
    seen_paths = set()
    checked = []
    for row in records:
        sid = row['sequence_id']
        assert set(row['quartet']) == set(PREFIXES)
        loaded = {}
        for prefix in PREFIXES:
            key = prefix + '-' + sid
            a, b, saved = first[key], last[key], row['quartet'][prefix]
            assert a == b, 'registered artifact changed during preservation'
            assert a['key'] == key and a['task_id'] == TASK
            assert type(a['bytes']) is int and 0 < a['bytes'] <= 32 * 1024**2
            assert a['bytes'] == saved['bytes'] and a['sha256'] == saved['sha256']
            assert a['url'].startswith('http://10.100.34.118:8081/')
            relative = Path(saved['relative_path'])
            assert not relative.is_absolute() and '..' not in relative.parts
            path = root / relative
            assert path not in seen_paths and path.is_file()
            seen_paths.add(path)
            assert not any(p.is_symlink() for p in (path, *path.parents))
            assert path.stat().st_size == saved['bytes'] and digest(path) == saved['sha256']
            if prefix != 'log':
                loaded[prefix] = json.loads(path.read_bytes())
        process, execution, report = (loaded[k] for k in ('process', 'execution', 'independent-targets'))
        assert type(process['exit_code']) is int and process['exit_code'] == 0
        assert process['automatic_retry'] is False
        assert execution['sequence'] == report['sequence_id'] == sid
        assert execution['failure'] is None and execution['automatic_retry'] is False
        assert type(execution['wall_seconds']) in (int, float)
        assert math.isfinite(execution['wall_seconds']) and execution['wall_seconds'] >= 0
        checked.append(dict(sequence_id=sid, quartet=row['quartet'],
                            child_exit_code=0, child_wall_seconds=execution['wall_seconds']))
    # Re-read every saved file after parsing all reports; no stale in-memory seal.
    for row in records:
        for saved in row['quartet'].values():
            path = root / saved['relative_path']
            assert path.stat().st_size == saved['bytes'] and digest(path) == saved['sha256']
    return dict(kind='legacy_teacher_saved_subset_registration_binding_v1',
                task_id=TASK, worker_id=expected_worker, sequences=checked,
                observed_task_status_before=before['task_status'],
                observed_task_status_after=after['task_status'],
                selected_registration_and_saved_bytes_unchanged=True,
                original30_source_checker_still_required=True,
                independent_SDK_observation_provenance_still_required=True,
                saved_cross_host_transport_SHA_still_required=True,
                whole45_completed_claimed=False, full46_six_scope_join_still_required=True,
                full_teacher_scientific_acceptance=False, priority_training_admitted=False)
