"""Count retained CI state paths and reconcile them with committed work per component.

This read-only stage locates late histories for numerical replay. It does not run
the candidate or establish that its trigger is absent.
"""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import sys


BINDINGS_SHA = '583100247c4078ec6f4a2c050cfc8909ec094637b0462f21cb7f99c61c70ac77'


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def event_charges(db, case):
    charges = Counter()
    previous = '0' * 64
    event_count = 0
    for ordinal, event_id, payload in db.execute('SELECT ordinal,event_id,audit FROM events ORDER BY ordinal'):
        audit = json.loads(payload)
        assert ordinal == event_count and event_id == audit['event_id']
        assert audit['sequence_id'] == case['sequence_id'] and audit['previous_audit_sha256'] == previous
        encoded = json.dumps(audit, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        previous = hashlib.sha256(encoded).hexdigest()
        rows = audit['components']
        current = {row['component']: row['state_updates'] for row in rows}
        assert len(current) == len(rows)
        assert all(type(n) is int and n >= 0 for n in current.values())
        assert sum(current.values()) == audit['state_updates']
        charges.update(current)
        event_count += 1
    meta = json.loads(db.execute("SELECT v FROM meta WHERE k='state'").fetchone()[0])
    assert meta['events'] == event_count == case['events']
    assert meta['audit_sha256'] == previous
    assert meta['n'] == case['expected_original_factor_rows']
    return charges


def check_observation_order(db, expected):
    count = 0
    for i, timestamp, source, name, data in db.execute(
        'SELECT i,state_us,source,node_id,raw FROM observations ORDER BY i'
    ):
        raw = json.loads(data)
        assert i == count and (timestamp, source, name) == (raw['state_us'], raw['node']['source_id'], raw['node']['node_id'])
        count += 1
    assert count == expected
    assert db.execute('SELECT count(DISTINCT i) FROM potentials').fetchone()[0] == count


def inspect_component(db, component, audited_work):
    assert type(component) is int and component > 0
    ns = f'pc{component}_'
    # Sorting by depth exposes every predecessor before any of its children.
    sql = f'''SELECT s.h,p.depth,p.root,p.previous_root,o.state_us,o.source,o.node_id,s.payload
              FROM {ns}states s LEFT JOIN {ns}prefixes p ON p.h=s.h
              LEFT JOIN {ns}observations o ON o.i=p.depth-1 ORDER BY p.depth,s.h'''
    retained = {}
    births = ordered = late = late_steps = 0
    first_late = None
    for handle, depth, root, predecessor, stamp, source, name, payload in db.execute(sql):
        assert type(depth) is int and depth > 0 and type(root) is int
        assert type(stamp) is int and type(source) is int and isinstance(name, str) and name
        event_order = (stamp, source, name)
        state = json.loads(payload)
        mean = state['mean']
        assert len(mean) == 9 and all(math.isfinite(v) for v in mean)
        assert all(v > 0 for v in mean[3:6])
        length = 1
        stored_order = event_order
        if predecessor is None:
            assert root == depth - 1
            births += 1
        else:
            parent_depth, parent_root, parent_length, last_order = retained[predecessor]
            assert parent_depth < depth and parent_root == root
            length += parent_length
            stored_order = max(event_order, last_order)
            if event_order > last_order:
                ordered += 1
            else:
                late += 1
                late_steps += length
                if first_late is None:
                    first_late = dict(handle=handle, previous_root=predecessor, root=root, history_length=length)
        assert tuple(state['last_order']) == stored_order and state['last_us'] == stored_order[0]
        assert handle not in retained
        retained[handle] = (depth, root, length, stored_order)
    count, = db.execute(f'SELECT count(*) FROM {ns}states').fetchone()
    assert count == len(retained) == births + ordered + late
    derived = births + ordered + late_steps
    return dict(component=component, retained_states=count, births=births, in_order=ordered,
                late_histories=late, late_history_steps=late_steps, first_late_in_depth_order=first_late,
                committed_state_charges=audited_work, reconstructed_state_charges=derived,
                work_counts_agree=derived == audited_work)


def inspect(db, case):
    charges = event_charges(db, case)
    check_observation_order(db, case['expected_original_factor_rows'])
    catalog = dict(db.execute('SELECT component,live FROM component_catalog'))
    assert set(charges) <= set(catalog) and all(status in (0, 1) for status in catalog.values())
    named = {int(m.group(1)) for name, in db.execute("SELECT name FROM sqlite_schema WHERE type IN ('table','view')")
             if (m := re.fullmatch(r'pc([1-9][0-9]*)_states', name))}
    assert set(catalog) == named
    outer_states, = db.execute('SELECT count(*) FROM states').fetchone()
    rows = []
    for component, live in sorted(catalog.items()):
        row = inspect_component(db, component, charges[component])
        rows.append(dict(live=bool(live), **row))
    totals = {k: sum(row[k] for row in rows) for k in
              ('retained_states','births','in_order','late_histories','late_history_steps',
               'committed_state_charges','reconstructed_state_charges')}
    return dict(events=case['events'], observations=case['expected_original_factor_rows'],
                components=len(rows), retired_components=sum(not r['live'] for r in rows),
                totals=totals, top_level_unmapped_states=outer_states,
                component_counts_reconciled=outer_states == 0 and all(r['work_counts_agree'] for r in rows),
                by_component=rows, intermediate_ci_results_examined=0,
                candidate_triggers_evaluated=False, full_unit_acceptance=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit', type=int, required=True)
    parser.add_argument('--database', type=Path, required=True)
    parser.add_argument('--bindings', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or sys.platform != 'linux':
        raise RuntimeError('Run the database census on Linux with contract assertions enabled')
    assert file_sha(args.bindings) == BINDINGS_SHA
    bindings = json.loads(args.bindings.read_bytes())
    assert args.unit in bindings['same_sequence_historical_controls']
    row, = [r for r in bindings['source_bound_units'] if r['unit'] == args.unit]
    dbfile = args.database.resolve(strict=True)
    assert all(not Path(str(dbfile) + ext).exists() for ext in ('-wal', '-shm', '-journal'))
    expected = row['registered_db']
    assert dbfile.stat().st_size == expected['bytes'] and file_sha(dbfile) == expected['sha256']
    with closing(sqlite3.connect(dbfile.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        result = inspect(db, row['case'])
    assert file_sha(dbfile) == expected['sha256']
    result.update(unit=args.unit, producer=row['task'], registered_db=expected, bindings_sha256=BINDINGS_SHA)
    with args.output.open('x') as out:
        json.dump(result, out, indent=2, sort_keys=True, allow_nan=False)
        out.write('\n')
    print(json.dumps({k: result[k] for k in ('unit','events','components','totals','component_counts_reconciled')}), flush=True)
    if not result['component_counts_reconciled']:
        raise SystemExit('Retained state charges differ from original production audit')


if __name__ == '__main__':
    main()

