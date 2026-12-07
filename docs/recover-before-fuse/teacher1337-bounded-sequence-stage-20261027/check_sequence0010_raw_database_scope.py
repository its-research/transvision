"""Read-only source/schedule preparation for original raw teacher0010 SQLite.

No oracle runs here. Complete target/model/trajectory acceptance remains separate.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import sqlite3
import time

B = Path('/Volumes/Data/test/recover-before-fuse')
RANK = B / 'teacher1337-original-rank-transport-20261027/rank6'
BIND = RANK / 'sequence0010-consumer-byte-binding.json'
BIND_SHA = '16091430730a7fce4fb7344400107c583ac4e57d25459c217762350bd4fed76a'
MANIFEST = RANK / 'current-original-input-readback/input-manifest.json'
MANIFEST_SHA = '5fc8aaf8fe0d78d1aa864b5860952aba43c1631e35a5594a800c865e0bb0e7de'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()

def stable_stat(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns

def ordinary(path):
    assert path.is_file() and not any(p.is_symlink() for p in [path, *path.parents])
    return path

def main():
    assert not __import__('sys').flags.optimize
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.absolute()
    assert out.is_relative_to(B) and not out.exists()
    assert not any(p.is_symlink() for p in [out, *out.parents])
    started = time.monotonic()
    assert sha(ordinary(BIND)) == BIND_SHA
    binding = json.loads(BIND.read_bytes())
    assert binding['task_id'] == 'da292c8e4a084b689f8b1daedbc42cbd'
    assert binding['rank'] == 6 and binding['sequence'] == '0010'
    members = {Path(m['path']).name: m for m in binding['members']}
    assert len(members) == 7
    selected = {}
    for name in ('plan.json', 'receipt.json', 'sequence-0.sqlite'):
        m = members[name]
        p = ordinary(Path(m['path']))
        before = stable_stat(p)
        assert before[2] == m['bytes'] and sha(p) == m['sha256']
        assert stable_stat(p) == before
        selected[name] = p, before
    plan = json.loads(selected['plan.json'][0].read_bytes())
    receipt = json.loads(selected['receipt.json'][0].read_bytes())
    assert receipt['status'] == 'software_replay_completed' and receipt['fixture'] is False
    assert receipt['completed_events'] == plan['expected_events'] == 124
    assert receipt['completed_sequences'] == plan['expected_sequences'] == ['0010']
    assert receipt['databases'] == {'0010': {'path': 'sequence-0.sqlite', 'sha256': members['sequence-0.sqlite']['sha256']}}
    assert plan['fixture'] is False
    assert plan['protocol']['dataset'] == 'spd' and plan['protocol']['split'] == 'train'
    config = plan['configuration']
    assert set(config) == {'allocation', 'backend', 'history_features', 'limits', 'method', 'state'}
    assert config['allocation'] == 'teacher' and config['method'] == 'rbf'
    assert config['backend'] == 'exclusive_root_partition_regions_v1' and config['history_features'] is True
    assert plan['model_binding']['seed'] == 1337
    assert sha(ordinary(MANIFEST)) == MANIFEST_SHA
    manifest = json.loads(MANIFEST.read_bytes())
    relative = 'artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed1337/events.json'
    entries = [r for r in manifest['files'] if r['name'] == relative]
    assert len(entries) == 1
    source = ordinary(B / relative)
    assert source.stat().st_size == entries[0]['bytes'] and sha(source) == entries[0]['sha256']
    events = [e for e in json.loads(source.read_bytes())['events'] if e['sequence_id'] == '0010']
    assert len(events) == 124 and len({e['event_id'] for e in events}) == 124
    assert hashlib.sha256(canonical(events)).hexdigest() == plan['events_sha256']
    database = selected['sequence-0.sqlite'][0]
    with sqlite3.connect(database.as_uri() + '?mode=ro&immutable=1', uri=True) as connection:
        connection.execute('PRAGMA query_only=ON')
        assert connection.execute('PRAGMA query_only').fetchone() == (1,)
        meta = {k: json.loads(v) for k, v in connection.execute('SELECT k,v FROM meta')}
        assert meta['schema'] == 'persistent_exclusive_completion_teacher_raw_probe_witness_v1'
        assert meta['sequence_id'] == '0010'
        # These are separate representations with an exact, complete mapping.
        assert 'state' not in config['limits']
        assert meta['config'] == dict(config['limits'], state=config['state'])
        observed = list(connection.execute('SELECT ordinal,event_id FROM events ORDER BY ordinal'))
        assert observed == [(i, e['event_id']) for i, e in enumerate(events)]
        witnesses = connection.execute('SELECT count(*) FROM priority_probe_witnesses').fetchone()[0]
        assert witnesses == 24855
    for p, before in selected.values():
        assert stable_stat(p) == before
    assert sha(BIND) == BIND_SHA and sha(MANIFEST) == MANIFEST_SHA
    record = {
        'at': datetime.datetime.now().astimezone().isoformat(),
        'kind': 'teacher1337_original0010_raw_SQLite_metadata_schedule_preflight',
        'entry_sha256': sha(__file__), 'consumer_binding_sha256': BIND_SHA,
        'database': str(database), 'database_bytes': members['sequence-0.sqlite']['bytes'],
        'database_sha256': members['sequence-0.sqlite']['sha256'],
        'original_event_asset_sha256': entries[0]['sha256'], 'original_input_manifest_sha256': MANIFEST_SHA,
        'actual_stored_events': len(observed), 'original_schedule_order_and_event_ids_equal': True,
        'actual_stored_witness_rows': witnesses, 'all_raw_state_and_limit_fields_exactly_equal': True,
        'experiment_metadata_teacher_method_and_backend_strictly_bound': True,
        'raw_SQLite_read_without_compact_decoder': True,
        'full_DB_SHA_and_selected_metadata_SHA_passed': True,
        'wall_seconds': time.monotonic() - started,
        'oracle_executed': False, 'numeric_execution': False, 'new_retry_authorized': False,
        'runtime_and_storage_for_full_numeric_admitted': False,
        'teacher_targets_accepted': False, 'full46_accepted': False,
        'remote_task_modified': False, 'source_data_deleted': False,
    }
    with out.open('x') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'receipt': str(out), 'sha256': sha(out), 'events': len(observed),
                      'witness_rows': witnesses, 'numeric_execution': False}), flush=True)

if __name__ == '__main__':
    main()
