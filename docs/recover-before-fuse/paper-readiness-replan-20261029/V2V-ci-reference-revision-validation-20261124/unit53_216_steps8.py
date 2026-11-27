"""Run the original report with late-history replay distributed over eight processes."""
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import importlib
import inspect
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sqlite3
import sys

from unit53_216_steps import Steps, instrument

WORKERS = 8
OUT = Path('/result/steps')
ATTEMPT = 'ssh216-unit53-ci-steps8-20261126'


def open_db(database):
    db = sqlite3.connect(Path(database).as_uri() + '?mode=ro&immutable=1', uri=True)
    db.execute('PRAGMA query_only=ON')
    return db


def check_blas(pools):
    pool, = pools
    assert pool['sha256'] == '9254d0854dd7615e11de28d771ae408878ca8123a7ac204f21e4cc7a376cc2e5'
    assert pool['RTLD_NOLOAD'] is True and pool['interfaces']
    assert all(item['threads'] == 1 for item in pool['interfaces'])


def replay_rank(rank, assignments, database, package, config):
    sys.path.insert(0, str(package))
    import direct_ci_case as direct
    import verify_late_ci_histories as late

    math_env, blas, _, _ = direct.environment(package, direct.PREFILTER)
    check_blas(blas)
    steps = Steps(OUT / f'rank-{rank}.jsonl', attempt=ATTEMPT, rank=rank)
    instrument(late, 'replay_one', [
        ('prev=row', "_step_log('ci_step_complete', ci_step=index)", False),
    ], steps.emit)
    steps.emit('rank_start', components=len(assignments),
               total_histories=sum(len(items) for _, items in assignments))
    results = {}
    samples = []
    try:
        with closing(open_db(database)) as db:
            for component, items in assignments:
                if not items:
                    continue
                steps.emit('component_start', component=component, total_histories=len(items))
                max_mean = max_cov = 0.0
                ci_steps = nonpositive = corrected = non_bitwise = 0
                for ordinal, handle in items:
                    assert ordinal % WORKERS == rank
                    payload, = db.execute(f'SELECT payload FROM pc{component}_states WHERE h=?', (handle,)).fetchone()
                    history = late.ordered_history(db, component, handle)
                    steps.emit('history_start', component=component, handle=handle, history_ci_steps=len(history)-1)

                    def observe(info):
                        nonlocal nonpositive, corrected
                        nonpositive += 1
                        corrected += info.get('candidate_matches_independent_QR') is True
                        if len(samples) < 12:
                            samples.append((component, ordinal, info['step'], dict(component=component, handle=handle, **info)))

                    mean, cov, exact = late.replay_one(history, json.loads(payload), config, math_env, observe)
                    max_mean, max_cov = max(max_mean, mean), max(max_cov, cov)
                    non_bitwise += int(not exact)
                    ci_steps += len(history) - 1
                    steps.emit('history_complete', exact=exact)
                steps.emit('component_complete', component=component, component_histories=len(items),
                           component_ci_steps=ci_steps)
                results[component] = dict(histories=len(items), ci_steps=ci_steps,
                                          nonpositive=nonpositive, corrected_qr_match=corrected,
                                          non_bitwise_states=non_bitwise, max_mean=max_mean, max_cov=max_cov)
        assert steps.histories == sum(r['histories'] for r in results.values())
        assert steps.ci_steps == sum(r['ci_steps'] for r in results.values())
        steps.emit('rank_complete', histories=steps.histories, ci_steps=steps.ci_steps)
        return dict(rank=rank, pid=os.getpid(), results=results, samples=samples, blas=blas)
    except BaseException as exc:
        steps.emit('rank_failed', error=type(exc).__name__)
        raise
    finally:
        steps.close()


def split_histories(db, census, late_handles, emit):
    assignments = [[] for _ in range(WORKERS)]
    components = [r['component'] for r in census['by_component']]
    assert components == sorted(set(components))
    for row in census['by_component']:
        component = row['component']
        assert type(component) is int and component > 0
        mismatch = db.execute(f'''SELECT c.i FROM pc{component}_observations c
            LEFT JOIN observations o ON c.node_id=o.node_id
            WHERE o.i IS NULL OR c.raw IS NOT o.raw LIMIT 1''').fetchone()
        if mismatch is not None:
            raise ValueError(f'Component {component} has an unbound observation at {mismatch[0]}')
        ranks = [[] for _ in range(WORKERS)]
        handles = set()
        for ordinal, (handle, _) in enumerate(late_handles(db, component)):
            assert handle not in handles
            handles.add(handle)
            ranks[ordinal % WORKERS].append((ordinal, handle))
        assert len(handles) == row['late_histories']
        for rank, items in enumerate(ranks):
            if items:
                assignments[rank].append((component, items))
        emit('component_routed', component=component, histories=len(handles))
    assert all(assignments)
    return assignments


def combine(reports, census, emit):
    assert [r['rank'] for r in reports] == list(range(WORKERS))
    assert len({r['pid'] for r in reports}) == WORKERS
    for report in reports:
        check_blas(report['blas'])
    totals = Counter()
    max_mean = max_cov = 0.0
    for row in census['by_component']:
        component = row['component']
        results = [r['results'][component] for r in reports if component in r['results']]
        histories = sum(r['histories'] for r in results)
        ci_steps = sum(r['ci_steps'] for r in results)
        assert histories == row['late_histories'] and ci_steps + histories == row['late_history_steps']
        totals.update(histories=histories, ci_steps=ci_steps)
        for r in results:
            totals.update({k: r[k] for k in ('nonpositive', 'corrected_qr_match', 'non_bitwise_states')})
            max_mean, max_cov = max(max_mean, r['max_mean']), max(max_cov, r['max_cov'])
        emit('component_reconciled', component=component, component_histories=histories,
             component_ci_steps=ci_steps, histories=totals['histories'], ci_steps=totals['ci_steps'])
    assert math.isfinite(max_mean) and math.isfinite(max_cov)
    samples = sorted((w for r in reports for w in r['samples']), key=lambda w: w[:3])
    return totals, [w[3] for w in samples[:12]], max_mean, max_cov


def patch_parent(resumed, direct, charges, steps):
    emit = steps.emit
    instrument(direct, 'input_and_factor_history', [
        ('event_count += 1', "_step_log('event_complete', ordinal=ordinal, events=event_count, factor_rows=count)", False),
    ], emit)
    instrument(charges, 'inspect', [
        ('row = inspect_component(db, component, charges[component])', "_step_log('census_component_start', component=component, total_components=len(catalog))", True),
        ('rows.append(dict(live=bool(live), **row))', "_step_log('census_component_complete', component=component, components=len(rows), total_components=len(catalog), retained_states=row['retained_states'])", False),
    ], emit)
    resumed.input_and_factor_history = direct.input_and_factor_history
    resumed.inspect = charges.inspect

    def parallel(db, census, config):
        database = db.execute('PRAGMA database_list').fetchone()[2]
        package = Path(resumed.__file__).resolve().parent
        emit('ci_phase_start', total_components=census['components'],
             total_histories=census['totals']['late_histories'],
             total_ci_steps=census['totals']['late_history_steps']-census['totals']['late_histories'])
        assignments = split_histories(db, census, resumed.late_handles, emit)
        with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context('spawn')) as pool:
            futures = [pool.submit(replay_rank, rank, work, database, package, config)
                       for rank, work in enumerate(assignments)]
            reports = [f.result() for f in futures]
        with (OUT / 'ranks.json').open('x') as f:
            json.dump(reports, f, indent=2, sort_keys=True, allow_nan=False)
        return combine(reports, census, emit)

    original = inspect.getsource(resumed.scan_resumed)
    marker = '    totals = Counter()'
    end = "    assert totals['histories']"
    assert original.count(marker) == original.count(end) == 1
    prefix, tail = original.split(marker, 1)
    _, suffix = tail.split(end, 1)
    parallel_source = prefix + '    totals,samples,max_mean,max_cov = _parallel_replay(db,census,config)\n' + end + suffix
    resumed.__dict__['_parallel_replay'] = parallel
    instrument_parent = (
        '    inputs = input_and_factor_history(db,case,physical,math_env[\'np\'])',
        '    census = inspect(db,case)',
    )
    assert all(parallel_source.count(line) == 1 for line in instrument_parent)
    parallel_source = parallel_source.replace(instrument_parent[0],
        "    _step_log('event_phase_start', total_events=case['events'], total_factor_rows=case['expected_original_factor_rows'])\n" + instrument_parent[0])
    parallel_source = parallel_source.replace(instrument_parent[1],
        "    _step_log('census_phase_start')\n" + instrument_parent[1])
    resumed.__dict__['_step_log'] = emit
    exec(compile(parallel_source, resumed.__file__, 'exec'), resumed.__dict__)


def main():
    case = Path(sys.argv[1]).resolve(strict=True)
    assert case.name == 'resumed_ci_case.py'
    sys.path.insert(0, str(case.parent))
    resumed = importlib.import_module('resumed_ci_case')
    assert Path(resumed.__file__).resolve() == case
    import direct_ci_case as direct
    import scan_ci_state_charges as charges
    sys.argv = sys.argv[1:]
    output = Path(sys.argv[sys.argv.index('--output')+1])
    OUT.mkdir()
    steps = Steps(OUT / 'parent.jsonl', attempt=ATTEMPT)
    try:
        patch_parent(resumed, direct, charges, steps)
        steps.emit('review_start', unit=53, workers=WORKERS)
        resumed.main()
        report = json.loads(output.read_bytes())
        assert steps.events == report['inputs']['events']
        steps.emit('review_complete', events=steps.events,
                   histories=report['late_histories'], ci_steps=report['logical_late_ci_steps'])
    except BaseException as exc:
        steps.emit('review_failed', error=type(exc).__name__)
        raise
    finally:
        steps.close()


if __name__ == '__main__':
    main()
