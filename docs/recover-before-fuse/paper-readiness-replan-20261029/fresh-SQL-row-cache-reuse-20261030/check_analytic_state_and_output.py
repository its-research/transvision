"""Complete synthetic oracle path with a closed-form diagonal CI solution.

No admitted experiment data, model, GPU operation, resource limits, or live
process changes. Expected values are analytical, not computed by the oracle.
"""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import os
import sqlite3
import tempfile
import scoped_row_cache as candidate

P = Path(__file__).resolve().parent
ORACLE = Path('/Volumes/Data/test/recover-before-fuse/source-freezes/rbf-independent-fresh-branch-state-v3-normalized-admission-20261001/oracle.py')


def database(path, corruption=None):
    # Equal I9 covariances, coincident state times and CI weight1/2 give
    # covariance I9 and mean=(left+right)/2 exactly. No helper is used to
    # generate either stored states or the chosen-output expectation.
    covariance = [[float(i == j) for j in range(9)] for i in range(9)]
    first = [0., 0., 0., 4., 2., 1., 0., 0., 0.]
    second = [2., 0., 0., 4., 2., 1., 0., 0., 0.]
    fused = [1., 0., 0., 4., 2., 1., 0., 0., 0.]
    config = dict(process_noise=1., ci_weight=.5, survival_per_second=.9,
                  birth_score=.1, prune_score=.1, max_age_us=1000)
    db = sqlite3.connect(path)
    db.execute('CREATE TABLE meta(k TEXT PRIMARY KEY,v TEXT)')
    db.executemany('INSERT INTO meta VALUES(?,?)',
                   [('config', json.dumps({'state': config})), ('sequence_id', json.dumps('analytic'))])
    db.execute('CREATE TABLE component_catalog(component INTEGER PRIMARY KEY)')
    db.execute('INSERT INTO component_catalog VALUES(1)')
    db.execute('CREATE TABLE pc1_observations(i INTEGER PRIMARY KEY,raw TEXT)')
    for i, (mean, source, score) in enumerate([(first, 'aaa', .8), (second, 'bbb', .6)]):
        raw = dict(mean=mean, covariance=covariance, state_us=0, score=score,
                   node=dict(source_id=source, frame_id='frame', node_id='n'+str(i),
                             information_us=0, arrival_us=0),
                   features=[0.] * 138 + [1., 0., 0.])
        db.execute('INSERT INTO pc1_observations VALUES(?,?)', (i, json.dumps(raw)))
    db.execute('CREATE TABLE pc1_prefixes(h INTEGER PRIMARY KEY,parent INTEGER,depth INTEGER,choice INTEGER,root INTEGER,previous_root INTEGER)')
    db.executemany('INSERT INTO pc1_prefixes VALUES(?,?,?,?,?,?)',
                   [(1, 0, 1, -1, 0, None), (2, 1, 2, 0, 0, 1)])
    db.execute('CREATE TABLE pc1_potentials(i INTEGER,p INTEGER)')
    db.executemany('INSERT INTO pc1_potentials VALUES(?,?)', [(0, -1), (1, 0)])
    db.execute('CREATE TABLE pc1_states(h INTEGER PRIMARY KEY,payload TEXT)')
    for h, mean, source, node in [(1, first, 'aaa', 'n0'), (2, fused, 'bbb', 'n1')]:
        state = dict(mean=list(mean), covariance=[list(r) for r in covariance],
                     first_us=0, last_us=0, last_order=[0, source, node], max_score=.8)
        if h == 2:
            if corruption == 'mean':
                state['mean'][0] += .001
            elif corruption == 'covariance':
                state['covariance'][0][0] += .001
            elif corruption == 'last_order':
                state['last_order'][2] = 'wrong'
        db.execute('INSERT INTO pc1_states VALUES(?,?)', (h, json.dumps(state)))
    digest = hashlib.sha256(json.dumps(['forest-birth', 'n0'], sort_keys=True,
                            separators=(',', ':'), allow_nan=False).encode()).hexdigest()[:24]
    output = dict(track_id='analytic:'+digest, class_label='car', mean=fused,
                  covariance=covariance, score=.8)
    if corruption == 'output_identity':
        output['track_id'] = 'wrong'
    prediction = dict(box_reference_timestamp_us=0, decision_timestamp_us=0, predictions=[output])
    audit = dict(components=[dict(component=1, nodes=2, output_handle=2, expired_output_only=False)])
    db.execute('CREATE TABLE events(ordinal INTEGER PRIMARY KEY,prediction TEXT,audit TEXT)')
    db.execute('INSERT INTO events VALUES(?,?,?)', (0, json.dumps(prediction), json.dumps(audit)))
    db.commit()
    db.close()


def main():
    environment = dict(os.environ)
    assert candidate.sha(ORACLE) == candidate.ORIGINAL_SHA
    spec = importlib.util.spec_from_file_location('original_analytic_oracle', ORACLE)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    original_kernel = original.Kernel
    with tempfile.TemporaryDirectory(prefix='rbf-analytic-SQL-control-') as td:
        db = Path(td) / 'analytic.sqlite'
        database(db)
        digest = candidate.sha(db)
        baseline = original.verify_database(db, digest)
        with candidate.bind_original_kernel_io(original) as proof:
            cached = original.verify_database(db, digest)
        assert baseline == cached
        assert baseline['states'] == 2 and baseline['events'] == 1 and baseline['predictions'] == 1
        assert baseline['max_abs_error'] == 0 and baseline['atol'] == baseline['rtol'] == 1e-8
        assert original.Kernel is original_kernel
        rejected = []
        for kind in ('mean', 'covariance', 'last_order', 'output_identity'):
            path = Path(td) / (kind + '.sqlite')
            database(path, kind)
            for mode in ('original', 'cached'):
                try:
                    if mode == 'original':
                        original.verify_database(path, candidate.sha(path))
                    else:
                        with candidate.bind_original_kernel_io(original):
                            original.verify_database(path, candidate.sha(path))
                except AssertionError:
                    rejected.append(dict(corruption=kind, mode=mode))
                else:
                    raise AssertionError((kind, mode, 'corruption accepted'))
                assert original.Kernel is original_kernel
    assert environment == dict(os.environ)
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    result = dict(kind='fresh_SQL_analytic_state_output_software_control_v1', at=now.isoformat(),
        entry_SHA=candidate.sha(__file__), candidate_SHA=candidate.sha(P / 'scoped_row_cache.py'),
        original_oracle_SHA=candidate.ORIGINAL_SHA,
        analytical_expectation='equal diagonal I9 CI, zero time difference, equal weights; mean1 and covarianceI9',
        complete_original_report_equals_cached=baseline == cached, report=baseline,
        corruption_rejections=rejected, cache_proof=proof, environment_unchanged=True,
        original_experiment_data_or_model_used=False, existing_jobs_modified=False,
        real_sequence_parity_or_performance_qualified=False, scientific_acceptance=False)
    path = P / ('analytic-state-output-controls-' + now.strftime('%Y%m%dT%H%M%S') + '.json')
    with path.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(path=str(path), report_exact=True, rejected_cases=len(rejected),
                         scientific_acceptance=False)))


if __name__ == '__main__':
    main()
