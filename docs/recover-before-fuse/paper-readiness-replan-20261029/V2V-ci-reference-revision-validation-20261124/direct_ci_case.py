"""Read one direct-production database with the historical uncached CI accounting rule."""
import argparse
from contextlib import closing
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parent
ORIGINAL = '836d283c0b3562627fa25fe276ea87ca837ab4da4e588e3d74c747179dbe79b4'
PREFILTER = 'dd224176f3a3ddec4ffb7c9e3b2bb4f76c52605df2874af9aaed48d4ee0a0f57'


def canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()


def input_and_factor_history(db, case, physical, np):
    """Compare untouched SQL factor rows with each original committed factor digest."""
    observations = iter(db.execute('SELECT i,node_id,source,frame,detection_index,state_us,arrival_us,score,raw,sha FROM observations ORDER BY i'))
    potentials = groupby(db.execute('SELECT i,p,w FROM potentials ORDER BY i,p'), key=lambda r:r[0])
    digest = hashlib.sha256()
    count = event_count = potential_entries = 0
    for ordinal, event_id, data in db.execute('SELECT ordinal,event_id,audit FROM events ORDER BY ordinal'):
        audit = json.loads(data)
        assert ordinal == event_count and event_id == audit['event_id'] == f"nominal-10hz:{case['sequence_id']}:{ordinal:06d}"
        assert audit['sequence_id'] == case['sequence_id'] and not audit['rescored_rows']
        new = audit['appended_rows']
        assert len(new) == audit['new_observations'] and audit['observation_count'] == count + len(new)
        for published in new:
            (i, node_id, source, frame, detection, state_us, arrival, score, raw, raw_sha) = next(observations)
            assert i == count and hashlib.sha256(raw).hexdigest() == raw_sha
            obj = json.loads(raw)
            node = obj['node']
            assert obj['sequence_id'] == case['sequence_id'] and obj['detection_index'] == detection
            assert (node['node_id'], node['source_id'], node['frame_id'], node['arrival_us']) == (node_id, source, frame, arrival)
            assert obj['state_us'] == state_us and 0 <= state_us <= node['information_us'] <= arrival
            assert obj['score'] == score and source in (0,1)
            f = np.asarray(obj['features'], dtype=np.float64)
            assert f.shape == (203,) and np.isfinite(f).all()
            physical(obj['mean'], obj['covariance'], score)
            row_index, group = next(potentials)
            row = [[p,w] for _,p,w in group]
            assert row_index == i and row == published and row and row[0][0] == -1
            assert all(-1 <= parent < i and math.isfinite(weight) for parent,weight in row)
            digest.update(canonical([i,raw_sha,row])+b'\n')
            potential_entries += len(row)
            count += 1
        assert digest.hexdigest() == audit['factor_rows_sha256']
        event_count += 1
    assert next(observations,None) is None and next(potentials,None) is None
    assert count == case['expected_original_factor_rows'] and event_count == case['events']
    return dict(events=event_count, rows=count, potential_entries=potential_entries, feature_dimensions=203,
                mean_dimensions=9, covariance_dimensions=[9,9], final_factor_sha256=digest.hexdigest(),
                all_raw_hashes_and_scalar_columns_verified=True, all_physical_input_rows_verified=True,
                all_event_factor_digests_verified=True)


def selected_runtime(root, manifest_sha, late):
    base = root/'frozen-runtime'
    late.validate_sources(base)
    files = {pin: json.loads(path.read_bytes())['sources'] for pin,path in [
        (ORIGINAL,root/'original-runtime-manifest.json'), (PREFILTER,root/'actual-runtime-manifest.json')]
        if late.checksum(path) == pin}
    assert set(files) == {ORIGINAL,PREFILTER} and manifest_sha in files
    different = {k for k in files[ORIGINAL] if files[ORIGINAL][k] != files[PREFILTER][k]}
    assert set(files[ORIGINAL]) == set(files[PREFILTER]) and len(files[ORIGINAL]) == 151
    assert different == {str(late.MODULES/'persistent_forest.py')}
    runtime = root/('original-runtime' if manifest_sha == ORIGINAL else 'frozen-runtime')
    for name in late.RUNTIME_FILES:
        path = late.MODULES/(name+'.py')
        pin = files[manifest_sha][str(path)]
        assert (runtime/path).stat().st_size == pin['bytes'] and late.checksum(runtime/path) == pin['sha256']
    return runtime


def environment(root, manifest_sha):
    import verify_late_ci_histories as late
    from verify_revision_samples import load_functions
    runtime = selected_runtime(root, manifest_sha, late)
    env, blas = late.load_math(runtime)
    namespace = dict(np=env['np'],math=math)
    load_functions(runtime/late.MODULES/'recoverable_states.py', ['_state'], namespace)
    witnesses = late.witness_controls(root/'witness.tar.gz', env)
    return env, blas, witnesses, namespace['_state']


def verify_result(row, result):
    case = row['case']
    assert result['unit'] == row['unit'] and result['producer'] == row['producer']
    assert result['database'] == row['database'] and result['archive'] == row['archive']
    assert result['production_manifest_sha256'] == row['production_manifest_sha256']
    assert result['formal_acceptance'] is result['all81_consistency_proven'] is False
    assert set(result['witnesses']) == {'34','43'}
    assert all(x['positive_equal_input_control'] is True and x['matches_frozen_full_mean_and_covariance'] is True
               and x['linear_QR_length'] < 0 for x in result['witnesses'].values())
    blas, = result['blas']
    assert blas['sha256'] == '9254d0854dd7615e11de28d771ae408878ca8123a7ac204f21e4cc7a376cc2e5' and blas['RTLD_NOLOAD'] is True
    assert blas['interfaces'] and all(x['threads']==1 for x in blas['interfaces'])
    inputs, census, evidence = result['inputs'], result['census'], result['late_replay']
    assert inputs['events'] == census['events'] == case['events']
    assert inputs['rows'] == census['observations'] == case['expected_original_factor_rows']
    assert inputs['feature_dimensions'] == 203 and inputs['mean_dimensions'] == 9 and inputs['covariance_dimensions'] == [9,9]
    assert inputs['potential_entries'] >= inputs['rows'] and len(bytes.fromhex(inputs['final_factor_sha256'])) == 32
    assert all(inputs[k] is True for k in ('all_raw_hashes_and_scalar_columns_verified','all_physical_input_rows_verified','all_event_factor_digests_verified'))
    assert census['component_counts_reconciled'] is True and census['top_level_unmapped_states'] == 0
    parts = census['by_component']
    assert len(parts) == census['components'] == len({x['component'] for x in parts})
    fields = ('retained_states','births','in_order','late_histories','late_history_steps','committed_state_charges','reconstructed_state_charges')
    totals = census['totals']
    for part in parts:
        assert part['work_counts_agree'] and all(type(part[k]) is int and part[k]>=0 for k in fields)
        assert part['retained_states'] == part['births'] + part['in_order'] + part['late_histories']
        assert part['committed_state_charges'] == part['reconstructed_state_charges'] == part['births']+part['in_order']+part['late_history_steps']
    for k in fields:
        assert totals[k] == sum(part[k] for part in parts)
    assert evidence['late_histories'] == totals['late_histories'] and evidence['intermediate_CI_calls'] == totals['late_history_steps'] - totals['late_histories']
    assert 0 <= evidence['nonpositive_intermediates'] <= evidence['intermediate_CI_calls']
    assert 0 <= evidence['triggers_checked_with_independent_QR'] <= evidence['nonpositive_intermediates']
    assert 0 <= evidence['final_states_differing_at_bit_level'] <= evidence['late_histories']
    assert all(math.isfinite(evidence[k]) and evidence[k]>=0 for k in ('max_abs_mean_error','max_abs_covariance_error'))
    assert len(evidence['sampled_trigger_witnesses']) == min(evidence['nonpositive_intermediates'], 12)
    assert result['requires_recursive_candidate_replay'] is (evidence['nonpositive_intermediates'] > 0)
    assert result['requires_roundoff_review'] is (evidence['final_states_differing_at_bit_level'] > 0)


def main():
    if not __debug__ or sys.platform != 'linux' or sys.version_info[:2] != (3,12):
        raise RuntimeError('Use the qualified Linux Python 3.12 environment')
    ap = argparse.ArgumentParser()
    ap.add_argument('--catalog-sha256', required=True)
    ap.add_argument('--unit', type=int, required=True)
    ap.add_argument('--database', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--qualify', action='store_true')
    args = ap.parse_args()
    import scan_ci_state_charges as charges
    import verify_late_ci_histories as late
    catalog_path = ROOT/'direct-ci-catalog.json'
    assert late.checksum(catalog_path) == args.catalog_sha256
    rows = json.loads(catalog_path.read_bytes())['units']
    row, = [r for r in rows if r['unit']==args.unit]
    env, blas, witnesses, physical = environment(ROOT,row['production_manifest_sha256'])
    if args.qualify:
        assert args.database is None
        import verify_revision_samples as samples
        runtime = ROOT/('original-runtime' if row['production_manifest_sha256']==ORIGINAL else 'frozen-runtime')
        full = samples.run(json.loads((ROOT/'validation-plan.json').read_bytes()),runtime,ROOT/'witness.tar.gz')
        assert set(full['reports']) == {'34','43'} and all(x['all_nine_means_and_full_covariance_match_QR'] for x in full['reports'].values())
        result = dict(manifest=row['production_manifest_sha256'],blas=blas,witnesses=witnesses,full_witnesses=full)
    else:
        file = args.database.resolve(strict=True)
        assert all(not Path(str(file)+ext).exists() for ext in ('-wal','-shm','-journal'))
        assert file.stat().st_size == row['database']['bytes'] and late.checksum(file) == row['database']['sha256']
        with closing(sqlite3.connect(file.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
            db.execute('PRAGMA query_only=ON')
            inputs = input_and_factor_history(db,row['case'],physical,env['np'])
            census = charges.inspect(db,row['case'])
            assert census['component_counts_reconciled'], 'Stored states do not explain the committed charge history'
            detail = late.scan(db,census,env)
        assert late.checksum(file) == row['database']['sha256']
        result = dict(unit=args.unit,producer=row['producer'],archive=row['archive'],database=row['database'],
                      catalog_sha256=args.catalog_sha256,production_manifest_sha256=row['production_manifest_sha256'],
                      inputs=inputs,census=census,late_replay=detail,blas=blas,witnesses=witnesses,
                      requires_recursive_candidate_replay=detail['nonpositive_intermediates']>0,
                      requires_roundoff_review=detail['final_states_differing_at_bit_level']>0,
                      formal_acceptance=False,all81_consistency_proven=False)
        verify_result(row,result)
    with args.output.open('x') as target:
        json.dump(result,target,sort_keys=True,allow_nan=False,separators=(',',':'))
        target.write('\n')


if __name__ == '__main__':
    main()

