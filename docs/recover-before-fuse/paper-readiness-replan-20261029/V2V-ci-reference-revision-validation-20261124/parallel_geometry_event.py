"""Process-parallel geometry rows and component-local membership queries."""
from concurrent.futures import ProcessPoolExecutor
import json
import math
from multiprocessing import get_context
import os
import re
import time


def score_rows(job):
    from transvision.models.event_track_v2x.forest_potentials import geometry_parent_logit
    observations, indexed, birth, noise = job
    result = []
    for index, parents in indexed:
        values = [birth if p < 0 else geometry_parent_logit(
            observations[index], observations[p], process_noise=noise) for p in parents]
        maximum = max(values)
        normalizer = maximum + math.log(math.fsum(math.exp(v - maximum) for v in values))
        result.append((index, tuple((p, v - normalizer) for p, v in zip(parents, values))))
    return os.getpid(), result


class ParallelGeometryScorer:
    def __init__(self, original, workers, group):
        if type(workers) is not int or workers < 2:
            raise ValueError('at least two scoring processes required')
        self.original, self.workers, self.group = original, workers, group
        self.signature = original.signature
        self.feature_recipe = original.feature_recipe
        self.pool = ProcessPoolExecutor(workers, mp_context=get_context('spawn'))

    def __call__(self, observations, support, decision_us):
        from transvision.models.event_track_v2x.forest_potentials import _check
        from transvision.models.event_track_v2x.identity_forest import ForestFactors
        _check(observations, support, decision_us, 4096, 4096**2)
        started = time.monotonic()
        indexed = list(enumerate(support))
        jobs = [(observations, indexed[offset::self.workers],
                 self.original.birth_logit, self.original.process_noise)
                for offset in range(min(self.workers, len(indexed)))]
        rows, pids = [], set()
        for pid, part in self.pool.map(score_rows, jobs):
            pids.add(pid)
            rows.extend(part)
        rows.sort(key=lambda row: row[0])
        if [index for index, _ in rows] != list(range(len(support))):
            raise ValueError('parallel geometry rows are incomplete')
        result = ForestFactors(tuple(o.node for o in observations), tuple(row for _, row in rows))
        # Keep the frozen implementation as an independent per-call parity gate.
        reference = self.original(observations, support, decision_us)
        if result != reference:
            raise ValueError('parallel geometry differs from frozen scorer')
        print('GEOMETRY_ROW_STEP', json.dumps(dict(group=self.group, rows=len(rows),
              total=len(support), pids=sorted(pids), seconds=time.monotonic()-started,
              frozen_parity=True)), flush=True)
        return result

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def member_sql(component):
    if type(component) is not int or component < 1:
        raise ValueError('positive component required')
    return f"""(SELECT component,local_i,global_i FROM materialized_members WHERE component={component}
        UNION ALL SELECT s.component,s.local_i+o.i-s.global_i,o.i
        FROM retired_member_spans s JOIN observations o ON o.i>=s.global_i AND o.i<s.global_i+s.n
        WHERE s.component={component})"""


def install_local_component_views(tracker, progress):
    """Preserve retired membership and restrict both UNION branches before joins."""
    db = tracker.db
    # Existing views and newly created views follow the same rewrite.
    def replace_view(component):
        for kind in ('observations', 'potentials'):
            name = f'pc{component}_{kind}'
            row = db.execute("SELECT sql FROM sqlite_master WHERE type='view' AND name=?", (name,)).fetchone()
            if row is None:
                continue
            sql = row[0]
            if 'component_members' not in sql:
                continue
            replacement = re.sub(r'\bcomponent_members\b', member_sql(component), sql)
            db.execute(f'DROP VIEW {name}')
            db.execute(replacement)
    for component, in db.execute('SELECT component FROM component_catalog').fetchall():
        replace_view(component)
    original = tracker.store.create_kernel
    def create(component, *args, **kwargs):
        kernel = original(component, *args, **kwargs)
        replace_view(component)
        return kernel
    tracker.store.create_kernel = create
    operations = 0
    last = time.monotonic()
    def sql_progress():
        nonlocal operations, last
        operations += 1
        now = time.monotonic()
        if now-last >= 30:
            progress.emit('SQL_VM_STEP')
            print('SQL_VM_OPERATIONS', progress.group, operations*1000000, flush=True)
            last = now
        return 0
    db.set_progress_handler(sql_progress, 1000000)


def score_context(job):
    """Read the committed pre-event history with a process-local read-only connection."""
    from pathlib import Path
    import sqlite3
    from transvision.models.event_track_v2x.forest_row_context import build_row_contexts
    from transvision.models.event_track_v2x.forest_potentials import GeometryForestScorer
    from transvision.models.event_track_v2x.persistent_forest import _raw
    path, new, offset, old_n, event_count, config, decision_us, sequence, birth, noise = job
    db = sqlite3.connect(Path(path).as_uri() + '?mode=ro', uri=True)
    try:
        db.execute('BEGIN')
        state = json.loads(db.execute("SELECT v FROM meta WHERE k='state'").fetchone()[0])
        if (state['n'], state['events']) != (old_n, event_count):
            raise ValueError('pre-event history changed during parallel context scoring')
        def older(lo, hi):
            for index, raw in db.execute('SELECT i,raw FROM observations WHERE state_us BETWEEN ? AND ? ORDER BY i', (lo, hi)):
                yield index, _raw(raw)
            for index, previous in enumerate(new[:offset], old_n):
                yield index, previous
        context, = build_row_contexts((new[offset],), old_count=old_n+offset,
                                      older_candidates=older, config=config,
                                      decision_us=decision_us, sequence_id=sequence)
        factors = GeometryForestScorer(birth_logit=birth, process_noise=noise)(
            context.observations, context.support, decision_us)
        row = tuple((-1 if parent < 0 else context.indices[parent], weight)
                    for parent, weight in factors.rows[-1])
        return offset, row, context.indices, os.getpid()
    finally:
        db.close()


def install_parallel_contexts(stream, parallel_scorer, *, verify=True):
    from transvision.models.event_track_v2x.persistent_cache_stream import RowContextScorer
    tracker = stream.tracker
    reference = RowContextScorer(tracker, parallel_scorer.original)

    def rows(observations, decision_us):
        if tracker.db.in_transaction:
            raise ValueError('parallel readers require a committed event boundary')
        if parallel_scorer.signature != reference.scorer_signature:
            raise ValueError('geometry scorer binding changed')
        new = tuple(observations)
        # Validate availability even for empty batches through the original entry.
        if not new:
            return reference.rows(new, decision_us)
        jobs = [(str(tracker.path), new, offset, tracker.n, tracker.meta['events'],
                 tracker.config.state, decision_us, tracker.sequence_id,
                 parallel_scorer.original.birth_logit, parallel_scorer.original.process_noise)
                for offset in range(len(new))]
        started = time.monotonic()
        results = []
        for result in parallel_scorer.pool.map(score_context, jobs):
            results.append(result)
            print('GEOMETRY_CONTEXT_STEP', json.dumps(dict(
                group=parallel_scorer.group, done=len(results), total=len(new), pid=result[3])), flush=True)
        if [r[0] for r in results] != list(range(len(new))):
            raise ValueError('parallel context coverage differs')
        answer = tuple(r[1] for r in results), tuple(r[2] for r in results)
        elapsed = time.monotonic()-started
        if verify and answer != reference.rows(new, decision_us):
            raise ValueError('parallel candidate contexts or scores differ from frozen entry')
        print('GEOMETRY_CONTEXT_COMPLETE', json.dumps(dict(group=parallel_scorer.group,
              pids=sorted({r[3] for r in results}), rows=len(new), parallel_seconds=elapsed,
              frozen_parity=verify)), flush=True)
        return answer
    stream.scoring.rows = rows


def install_live_indexed_queries(tracker):
    """Use indexed materialized members while a component is live."""
    from transvision.models.event_track_v2x.persistent_component_store import _Namespace
    original = _Namespace.execute
    db = tracker.db
    def execute(namespace, sql, parameters=()):
        resolved = namespace._sql(sql)
        names = [name for name in ('potentials', 'observations') if namespace.prefix+name in resolved]
        if namespace.connection is not db or not names or not sql.lstrip().upper().startswith('SELECT'):
            return original(namespace, sql, parameters)
        component = int(namespace.prefix[2:-1])
        live = db.execute('SELECT live FROM component_catalog WHERE component=?', (component,)).fetchone()
        if live != (1,):
            return original(namespace, sql, parameters)
        if db.execute('SELECT 1 FROM retired_member_spans WHERE component=? LIMIT 1', (component,)).fetchone():
            raise ValueError('live component unexpectedly has retired member spans')
        definitions = {
            'potentials': f"""(SELECT a.local_i AS i,CASE WHEN p.p=-1 THEN -1 ELSE b.local_i END AS p,p.w
                FROM materialized_members a JOIN potentials p ON p.i=a.global_i
                LEFT JOIN materialized_members b ON b.component=a.component AND b.global_i=p.p
                WHERE a.component={component})""",
            'observations': f"""(SELECT m.local_i AS i,o.node_id,o.source,o.frame,o.detection_index,
                o.state_us,o.arrival_us,o.score,o.raw,o.sha
                FROM materialized_members m JOIN observations o ON o.i=m.global_i WHERE m.component={component})"""
        }
        for name in names:
            resolved = re.sub(r'\b'+namespace.prefix+name+r'\b', definitions[name], resolved)
        return db.execute(resolved, parameters)
    _Namespace.execute = execute
