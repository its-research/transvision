"""Read original events0..5, hashes and stored bytes. No numerical oracle/model.

Case/window fixed by the already recorded first-divergence event4; no GT is read.
Never writes a source database or extracts a whole database to disk.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import sqlite3
import tarfile
import time

BASE = Path('/Volumes/Data/test/recover-before-fuse')
SOURCE_REPORT = BASE/'local-workspace/transvision/docs/recover-before-fuse/F-fixed0002-event3-support-enumeration-20261029/fixed0002-event3-exact-support-and-claim-scope.json'
SOURCE_REPORT_SHA = 'd1fc82c3e675be1c760c22821d933f0b94b8010a0fcb01fc856501004b69859a'
COMPARABILITY = BASE/'local-workspace/transvision/docs/recover-before-fuse/F-fixed3407-witness-executed-off-prefix-20261028/all17-existing-recovery-prestate-comparability.json'
COMPARABILITY_SHA = '86867ea12faf4b27e54fe9fc59b0e58d8621637743d1534f479564a4f5601258'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def identity(path):
    value = path.stat()
    return [value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns]


def ref(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.absolute()
    assert out.is_relative_to(BASE) and not any(p.is_symlink() for p in [out, *out.parents])
    out.mkdir(exist_ok=False)
    began = time.monotonic()
    save(out/'actual-start.json', dict(at=datetime.datetime.now().astimezone().isoformat(),
        entry=ref(Path(__file__)), fixed_sequence='0002', fixed_event_window=[0, 5],
        model_replay_or_numeric_oracle_executed=False, automatic_retry=False))
    try:
        assert sha(SOURCE_REPORT) == SOURCE_REPORT_SHA
        assert sha(COMPARABILITY) == COMPARABILITY_SHA
        report = json.loads(SOURCE_REPORT.read_bytes())
        original = next(r for r in json.loads(COMPARABILITY.read_bytes())['results'] if r['sequence'] == '0002')
        assert original['first_prediction_divergence_within_checked_prefix'] == 4
        database = next(Path(p) for p in report['source_sha256'] if p.endswith('/sequence-0.sqlite'))
        archive = next(Path(p) for p in report['source_sha256'] if p.endswith('.tar.gz'))
        before = {str(p): identity(p) for p in [database, archive]}
        for path in [database, archive]:
            assert not any(p.is_symlink() for p in [path, *path.parents])
            assert sha(path) == report['source_sha256'][str(path)]
        assert not any(Path(str(database)+suffix).exists() for suffix in ['-wal', '-shm', '-journal'])
        with tarfile.open(archive, 'r:gz') as stream:
            member = stream.getmember('rank-2/0002/sequence-0.sqlite')
            assert member.isfile() and member.size == 188735488
            raw = stream.extractfile(member).read()
        assert len(raw) == 188735488
        assert hashlib.sha256(raw).hexdigest() == report['off_database_member_sha256']
        main_db = sqlite3.connect(database.as_uri()+'?mode=ro&immutable=1', uri=True)
        off_db = sqlite3.connect(':memory:')
        off_db.deserialize(raw)
        del raw
        off_db.execute('PRAGMA query_only=ON')
        sides = {}
        for side, db in [('main', main_db), ('off', off_db)]:
            folder = out/side
            folder.mkdir()
            rows = db.execute('SELECT ordinal,prediction,audit FROM events WHERE ordinal BETWEEN 0 AND 5 ORDER BY ordinal').fetchall()
            assert [r[0] for r in rows] == list(range(6))
            items = []
            for ordinal, prediction_raw, audit_raw in rows:
                prediction_raw, audit_raw = bytes(prediction_raw), bytes(audit_raw)
                prediction = json.loads(prediction_raw)
                audit = json.loads(audit_raw)
                for name, data in [('prediction', prediction_raw), ('audit', audit_raw)]:
                    path = folder/('event%d-%s.json' % (ordinal, name))
                    with path.open('xb') as stream:
                        stream.write(data)
                components = []
                for component in audit['components']:
                    chosen = component['output_handle']
                    branch = next(b for b in component.get('branches', []) if b['handle'] == chosen)
                    keep = {k: component[k] for k in ['component', 'predecessors', 'decision_indices',
                            'indices_count', 'output_handle', 'output_sha256', 'merge_restart',
                            'expired_output_only'] if k in component}
                    keep['selected_branch'] = branch
                    components.append(keep)
                item = dict(ordinal=ordinal, prediction=ref(folder/('event%d-prediction.json' % ordinal)),
                    audit=ref(folder/('event%d-audit.json' % ordinal)),
                    prediction_top_level_keys=sorted(prediction), prediction_count=len(prediction['predictions']),
                    prediction_item_keys=sorted(prediction['predictions'][0]) if prediction['predictions'] else [],
                    component_outputs=components,
                    audit_scalar_source_fields={k: audit[k] for k in ['sequence_id', 'event_id',
                        'factor_rows_sha256', 'appended_rows', 'decision_indices', 'observation_count',
                        'new_observations', 'configuration_sha256', 'scorer_binding',
                        'prediction_sha256', 'recovery_enabled', 'rescored_rows'] if k in audit})
                if ordinal == 3:
                    c = next(c for c in components if c['component'] == 39)
                    payload = bytes(db.execute('SELECT payload FROM pc39_states WHERE h=?', (c['output_handle'],)).fetchone()[0])
                    with (folder/'event3-component39-selected-state.bin').open('xb') as stream:
                        stream.write(payload)
                    item['component39_selected_state'] = ref(folder/'event3-component39-selected-state.bin')
                items.append(item)
            sides[side] = items
            db.close()
        for path in [database, archive]:
            assert identity(path) == before[str(path)]
        proof = dict(at=datetime.datetime.now().astimezone().isoformat(),
            kind='fixed0002_existing_downstream_original_byte_readback_v1',
            entry=ref(Path(__file__)), fixed_case_report=ref(SOURCE_REPORT),
            original_all17_prefix_comparability=ref(COMPARABILITY),
            selection='Existing fixed event3, then first recorded divergence event4, window0..5; no GT/quality selection',
            original_database=dict(path=str(database), bytes=database.stat().st_size, sha256=report['source_sha256'][str(database)]),
            original_off_archive=dict(path=str(archive), bytes=archive.stat().st_size, sha256=report['source_sha256'][str(archive)]),
            original_off_database_SHA=report['off_database_member_sha256'],
            original_source_files_current_full_SHA_rechecked=True,
            source_stat_identities_unchanged_after_queries=True,
            off_original_database_deserialized_query_only=True, whole_database_file_copy_created=False,
            raw_committed_event_payloads=sides,
            model_or_numeric_oracle_or_GT_matching_or_task_modification=False,
            single_event_causal_effect_or_quality_gain_not_inferred=True,
            full_F_or_A_K_accepted=False, wall_seconds=time.monotonic()-began)
        save(out/'source-byte-readback.json', proof)
        save(out/'actual-exit.json', dict(at=datetime.datetime.now().astimezone().isoformat(), exit_code=0))
        print(json.dumps(dict(output=str(out), original_source_SHA_passed=True,
            exact_source_events_read=12, prediction_schema=sides['main'][4]['prediction_item_keys'],
            wall_seconds=proof['wall_seconds'], new_model_or_replay=False)))
    except BaseException as error:
        save(out/'failure.json', dict(at=datetime.datetime.now().astimezone().isoformat(),
            error_type=type(error).__name__, error=str(error), automatic_retry=False,
            original_sources_preserved=True))
        raise


if __name__ == '__main__':
    main()
