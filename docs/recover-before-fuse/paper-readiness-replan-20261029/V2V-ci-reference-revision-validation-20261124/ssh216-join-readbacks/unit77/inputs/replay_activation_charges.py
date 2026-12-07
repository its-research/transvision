"""Reconstruct frozen per-activation state charges from ordered root histories.

Each instance belongs to one component. The caller supplies _ensure_state
requests in production order, after applying that production version's output
filter. This checker counts work and never changes the production database.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Observation:
    previous: int | None
    order: tuple
    raw: bytes


class ActivationCharges:
    def __init__(self, lookup):
        self.lookup = lookup
        self.last_order = {}
        self.prefixes = {}
        self.cached = None
        self.charged = 0

    def begin(self, cached):
        if type(cached) is not bool:
            raise TypeError('Expected the cache mode of the actual production activation')
        self.cached = cached
        self.prefixes.clear()
        self.charged = 0

    def ordered_replay(self, handle):
        records = []
        while handle is not None:
            record = self.lookup(handle)
            records.append(record)
            handle = record.previous
        orders = [record.order for record in records]
        if len(orders) != len(set(orders)):
            raise ValueError('Ambiguous order in retained root history')
        return sorted(records, key=lambda record: record.order)

    def materialize(self, handle):
        if self.cached is None:
            raise RuntimeError('Begin the component activation before materializing a state')
        pending = {}
        while handle is not None and handle not in self.last_order:
            if handle in pending:
                raise ValueError('Cycle in retained root history')
            record = self.lookup(handle)
            pending[handle] = record
            handle = record.previous
        for node, record in reversed(pending.items()):
            previous = record.previous
            if previous is None or record.order > self.last_order[previous]:
                self.charged += 1
                self.last_order[node] = record.order
                continue
            history = self.ordered_replay(node)
            if self.cached:
                prefix = 0
                for observation in history:
                    key = (prefix, observation.raw)
                    if key not in self.prefixes:
                        self.prefixes[key] = len(self.prefixes) + 1
                        self.charged += 1
                    prefix = self.prefixes[key]
            else:
                self.charged += len(history)
            self.last_order[node] = history[-1].order

    def verify(self, expected):
        if type(expected) is not int or expected != self.charged:
            raise ValueError(f'Reconstructed {self.charged} state charges, committed {expected}')


def selected_handles(forest_source, expected_sha256):
    """Keep the original _predict traversal and every filter up to _ensure_state."""
    import ast
    import hashlib
    import math

    if hashlib.sha256(forest_source).hexdigest() != expected_sha256:
        raise ValueError('Production forest source SHA-256 differs')
    forest, = [n for n in ast.parse(forest_source).body if isinstance(n, ast.ClassDef)
               and n.name == 'PersistentForestTracker']
    predict, = [n for n in forest.body if isinstance(n, ast.FunctionDef) and n.name == '_predict']
    loops = [(i, n) for i, n in enumerate(predict.body) if isinstance(n, ast.For)
             and ast.unparse(n.iter) == 'sorted(latest.items())']
    index, roots = loops[0]
    assert len(loops) == 1
    target, = [i for i, statement in enumerate(roots.body) if isinstance(statement, ast.Assign)
               and ast.unparse(statement.value) == 'self._ensure_state(h)']
    calls = [node for node in ast.walk(predict) if isinstance(node, ast.Call)
             and ast.unparse(node.func) == 'self._ensure_state']
    assert len(calls) == 1
    roots.body = roots.body[:target] + [ast.Expr(value=ast.Yield(value=ast.Name(id='h', ctx=ast.Load())))]
    predict.body = predict.body[:index+1]
    module = ast.fix_missing_locations(ast.Module(body=[predict], type_ignores=[]))
    namespace = {'math':math}
    exec(compile(module, 'frozen_state_materialization_sites', 'exec'), namespace)
    return namespace['_predict']


class ComponentHistory:
    def __init__(self, db, component, config):
        from types import SimpleNamespace
        if type(component) is not int or component < 1:
            raise ValueError('Invalid production component')
        self.connection = db
        self.tables = f'pc{component}_'
        self.db = self
        self.config = SimpleNamespace(state=SimpleNamespace(**config))
        self.work = ActivationCharges(self.observation)

    def execute(self, statement, args):
        import re
        if not statement.lstrip().startswith('WITH RECURSIVE chain(h) AS'):
            raise ValueError('Unexpected production query while selecting state roots')
        statement = re.sub(r'\b(prefixes|observations)\b', lambda m:self.tables + m[0], statement)
        return self.connection.execute(statement, args)

    def _prefix(self, handle):
        from types import SimpleNamespace
        row = self.connection.execute(f'SELECT parent,root FROM {self.tables}prefixes WHERE h=?', (handle,)).fetchone()
        if row is None:
            raise ValueError(f'Missing prefix {handle}')
        return SimpleNamespace(parent_handle=row[0], root=row[1])

    def observation(self, handle):
        sql = f'''SELECT p.previous_root,o.state_us,o.source,o.node_id,o.raw
                  FROM {self.tables}prefixes p JOIN {self.tables}observations o ON o.i=p.depth-1 WHERE p.h=?'''
        previous, stamp, source, name, raw = self.connection.execute(sql,(handle,)).fetchone()
        return Observation(previous,(stamp,source,name),raw)

    def check_activation(self, prediction_time, audit, select, cached):
        self.work.begin(cached)
        last, = self.connection.execute(f'SELECT max(state_us) FROM {self.tables}observations WHERE i<?',
                                        (audit['nodes'],)).fetchone()
        expired = last is not None and prediction_time-last > self.config.state.max_age_us
        assert expired is audit['expired_output_only']
        active = {row['handle']: row['sha256'] for row in audit['active']}
        chosen = audit['output_handle']
        if len(active) != len(audit['active']):
            raise ValueError('Duplicate active branch handle')
        if chosen in active and active[chosen] != audit['output_sha256']:
            raise ValueError('Output prefix differs from active branch')
        pins = {**active, chosen: audit['output_sha256']}
        beam = 'full_model_support_still_in_beam' in audit
        if beam and audit['merge_retained_beams_only']:
            raise ValueError('Beam merge requires independent reconstruction of inherited states')
        handles = [r['handle'] for r in audit['branches']]
        expected = list(active) if beam else sorted(pins)
        if handles != expected or chosen not in handles:
            raise ValueError('Committed branch order differs from production traversal')
        for branch in audit['branches']:
            handle = branch['handle']
            archived, = self.connection.execute(f'SELECT sha FROM {self.tables}prefixes WHERE h=?',
                                                (handle,)).fetchone()
            if archived != pins[handle] or (not beam and branch['sha256'] != archived):
                raise ValueError('Retained branch prefix differs from committed identity')
            if not expired:
                for root_handle in select(self,handle,prediction_time):
                    self.work.materialize(root_handle)
        self.work.verify(audit['state_updates'])


def replay_archive(db, case, intervals, source_dir):
    """Check every committed activation and final materialized state identity."""
    import hashlib
    import json
    from types import SimpleNamespace
    from scan_ci_state_charges import event_charges

    def digest(value):
        encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        return hashlib.sha256(encoded).hexdigest()

    totals = event_charges(db, case)
    histories = {}
    events = iter(db.execute('SELECT ordinal,prediction,audit FROM events ORDER BY ordinal'))
    previous = '0' * 64
    consumed = 0
    activations = 0
    for interval in intervals:
        if interval['first'] != consumed or not consumed <= interval['last'] < case['events']:
            raise ValueError('Production intervals overlap or leave missing events')
        source = (source_dir / interval['forest_path']).read_bytes()
        select = selected_handles(source, interval['forest_sha256'])
        if interval.get('config_from_archive') is True:
            config = json.loads(db.execute("SELECT v FROM meta WHERE k='config'").fetchone()[0])
        else:
            config = interval['config']
        pin = digest(config)
        for expected in range(consumed, interval['last'] + 1):
            ordinal, raw_prediction, raw_audit = next(events)
            prediction, audit = json.loads(raw_prediction), json.loads(raw_audit)
            commit = prediction.pop('commit_sha256')
            if (ordinal != expected or audit['configuration_sha256'] != pin
                    or prediction['previous_commit_sha256'] != previous or commit != digest(prediction)
                    or audit['prediction_sha256'] != commit or prediction['sequence_id'] != case['sequence_id']):
                raise ValueError(f'Prediction or configuration binding differs at event {expected}')
            stamp = prediction['box_reference_timestamp_us']
            for row in audit['components']:
                n = row['component']
                if n not in histories:
                    histories[n] = ComponentHistory(db, n, config['state'])
                history = histories[n]
                # Accepted resource changes may alter the configuration at resume.
                history.config.state = SimpleNamespace(**config['state'])
                history.check_activation(stamp, row, select, interval['cached'])
                activations += 1
            previous = commit
            consumed += 1
    if consumed != case['events'] or next(events,None) is not None:
        raise ValueError('Missing production intervals')
    meta = json.loads(db.execute("SELECT v FROM meta WHERE k='state'").fetchone()[0])
    if meta['prediction_sha256'] != previous:
        raise ValueError('Final prediction digest differs')
    retained = 0
    for n, in db.execute('SELECT component FROM component_catalog'):
        states = {} if n not in histories else histories[n].work.last_order
        count = 0
        for h, payload in db.execute(f'SELECT h,payload FROM pc{int(n)}_states'):
            if states.get(h) != tuple(json.loads(payload)['last_order']):
                raise ValueError(f'Retained state identity or order differs for component {n}, handle {h}')
            count += 1
        if count != len(states):
            raise ValueError(f'Missing retained state for component {n}')
        retained += count
    return dict(events=consumed, component_activations=activations, retained_states=retained,
                state_charges=sum(totals.values()), full_unit_acceptance=False)


def main():
    import argparse
    import json
    from pathlib import Path
    import sqlite3
    import sys
    from contextlib import closing
    from scan_ci_state_charges import file_sha

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--database', type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != 'linux' or not __debug__:
        raise RuntimeError('Use a remote Linux worker with assertions enabled')
    if file_sha(args.manifest) != args.manifest_sha256:
        raise ValueError('Interval manifest SHA-256 differs')
    spec = json.loads(args.manifest.read_bytes())
    if file_sha(args.database) != spec['database_sha256']:
        raise ValueError('Archive database SHA-256 differs')
    with closing(sqlite3.connect(args.database.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        result = replay_archive(db,spec['case'],spec['intervals'],args.manifest.parent)
    if file_sha(args.database) != spec['database_sha256']:
        raise ValueError('Archive database changed')
    print(json.dumps(dict(result,manifest_sha256=args.manifest_sha256,database_sha256=spec['database_sha256'])))


if __name__ == '__main__':
    main()
