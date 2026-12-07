"""Independently follow stored prefix parent edges; no tracker imports or replay."""
from pathlib import Path
import datetime
import hashlib
import json
import sqlite3
import tarfile

ROOT = Path(__file__).resolve().parent
R = ROOT / 'full-readback-9bd5ab6dde264728ab4b4195c63c8c21'
OUT = ROOT / 'output-ancestor-readonly-20261025'


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    assert not __import__('sys').flags.optimize
    original = json.loads((R / 'independent-byte-readback.json').read_bytes())['metadata']
    archive = R / 'registered-candidate.tar'
    assert sha(archive) == original['archive_sha256']
    files = original['manifest']['files']
    reports = []
    with tarfile.open(archive) as t:
        for case in ('physical_path_crossing', 'geometric_occlusion_reappearance'):
            db = OUT / (case + '.sqlite')
            expected = files[case + '/tracker.sqlite']
            assert sha(db) == expected['sha256'] and db.stat().st_size == expected['bytes']
            rows = []
            con = sqlite3.connect(db.as_uri() + '?mode=ro&immutable=1', uri=True)
            con.execute('PRAGMA query_only=ON')
            assert con.execute('PRAGMA query_only').fetchone()[0] == 1
            previous = {}
            names = sorted((n for n in files if n.startswith(case + '/') and n.endswith('-audit.json')),
                           key=lambda n: int(n.split('/')[1].split('-')[0]))
            assert len(names) == 21
            try:
                for name in names:
                    raw = t.extractfile(name).read()
                    assert len(raw) == files[name]['bytes'] and hashlib.sha256(raw).hexdigest() == files[name]['sha256']
                    a = json.loads(raw)
                    for c in a['components']:
                        component = c['component']
                        assert type(component) is int and component > 0
                        table = f'pc{component}_prefixes'

                        def prefix(handle):
                            row = con.execute(f'SELECT h,parent,depth,choice,sha FROM {table} WHERE h=?', (handle,)).fetchone()
                            assert row is not None and row[0] == handle
                            return row

                        current = prefix(c['output_handle'])
                        assert current[2] == c['nodes'] and current[4] == c['output_sha256']
                        if component in previous and not c['merge_restart']:
                            old = previous[component]
                            assert current[2] >= old['nodes']
                            cursor = current
                            appended = []
                            visited = set()
                            while cursor[2] > old['nodes']:
                                assert cursor[0] not in visited
                                visited.add(cursor[0])
                                appended.append(dict(handle=cursor[0], depth=cursor[2], choice=cursor[3]))
                                parent = prefix(cursor[1])
                                assert parent[2] == cursor[2] - 1
                                cursor = parent
                            rows.append(dict(
                                event_member=name, event_audit_sha256=files[name]['sha256'],
                                component=component, global_fallback_used=a['global_fallback_used'],
                                current_output=c['output_handle'], previous_output=old['output_handle'],
                                previous_depth=old['nodes'], current_depth=current[2],
                                reconstructed_ancestor=cursor[0],
                                ancestor_matches_previous_handle=cursor[0] == old['output_handle'],
                                ancestor_matches_previous_SHA=cursor[4] == old['output_sha256'],
                                output_equals_fallback=c['output_handle'] == c['fallback_handle'],
                                appended_nodes=len(appended), appended_choices_all_birth=all(x['choice'] == -1 for x in appended),
                                appended_prefixes=appended,
                                stored_output_recovery_records=len(c['recovery_events'])))
                        previous[component] = c
                assert con.total_changes == 0
            finally:
                con.close()
            assert sha(db) == expected['sha256']
            reports.append(dict(case=case, database=str(db), database_sha256=expected['sha256'],
                                events=21, database_unchanged=True, transitions=rows))
    transitions = [row for report in reports for row in report['transitions']]
    passing = all(row['global_fallback_used'] and row['output_equals_fallback']
                  and row['ancestor_matches_previous_handle'] and row['ancestor_matches_previous_SHA']
                  and row['appended_choices_all_birth'] and row['stored_output_recovery_records'] == 0
                  for row in transitions)
    result = dict(
        checked_at=datetime.datetime.now().astimezone().isoformat(),
        reader_sha256=sha(Path(__file__)), archive_sha256=original['archive_sha256'],
        reports=reports, transitions=len(transitions),
        all_40_postinitial_output_ancestors_equal_previous_outputs=len(transitions) == 40 and passing,
        conclusion='These output histories preserve the previous output exactly and append only births; they do not provide a recovered-output branch witness.' if len(transitions) == 40 and passing else 'Recorded ancestry mismatches require investigation; do not infer recovery or acceptance.',
        limitations=['Read-only prefix/decision ancestry check, not a repeated state or posterior calculation.',
                     'No conclusion about all internal discovered or expanded frontier branches.',
                     'No recovery-advantage or full F acceptance.'],
        tracker_modules_imported=False, replay_rerun=False, inputs_or_budgets_changed=False,
        full_F_accepted=False, full_A_K_accepted=False)
    path = OUT / 'independent-output-ancestor-report.json'
    assert not path.exists()
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(report=str(path), sha256=sha(path), transitions=len(transitions), all_40_match=len(transitions) == 40 and passing)))


if __name__ == '__main__':
    main()
