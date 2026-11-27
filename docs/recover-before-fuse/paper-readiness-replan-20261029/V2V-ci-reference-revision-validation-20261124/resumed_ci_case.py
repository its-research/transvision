"""Check intermediate CI results in a resumed archive after exact charge reconciliation."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

from direct_ci_case import PREFILTER, environment, input_and_factor_history
from scan_ci_state_charges import file_sha, inspect
from verify_late_ci_histories import late_handles, ordered_history, replay_one


def read_pinned(path, expected):
    if file_sha(path) != expected:
        raise ValueError(f'Source identity differs for {path.name}')
    return json.loads(path.read_bytes())


def scan_resumed(db, spec, receipt, math_env, physical):
    case = spec['case']
    if (receipt['unit'] != case['unit'] or receipt['database_sha256'] != spec['database_sha256']
            or receipt['archive'] != spec['archive'] or receipt['events'] != case['events']
            or receipt['full_unit_acceptance'] is not False):
        raise ValueError('Charge receipt belongs to another archive or checker')
    inputs = input_and_factor_history(db,case,physical,math_env['np'])
    config = json.loads(db.execute("SELECT v FROM meta WHERE k='config'").fetchone()[0])['state']
    assert config['ci_weight'] == .5 and config['process_noise'] == .1
    census = inspect(db,case)
    counts = census['totals']
    assert census['top_level_unmapped_states'] == 0
    assert counts['committed_state_charges'] == receipt['state_charges']
    assert counts['retained_states'] == receipt['retained_states']
    totals = Counter()
    samples = []
    max_mean = max_cov = 0.
    for row in census['by_component']:
        component = row['component']
        assert type(component) is int and component > 0
        # A component can renumber rows. Verify that the bytes that enter CI
        # are the original published observations under their stable node ID.
        mismatch = db.execute(f'''SELECT c.i FROM pc{component}_observations c
            LEFT JOIN observations o ON c.node_id=o.node_id
            WHERE o.i IS NULL OR c.raw IS NOT o.raw LIMIT 1''').fetchone()
        if mismatch is not None:
            raise ValueError(f'Component {component} has an unbound observation at {mismatch[0]}')
        histories = steps = 0
        for handle, payload in late_handles(db,component):
            history = ordered_history(db,component,handle)
            steps += len(history)
            histories += 1

            def observe(info):
                totals['nonpositive'] += 1
                if info.get('candidate_matches_independent_QR') is True:
                    totals['corrected_qr_match'] += 1
                if len(samples) < 12:
                    samples.append(dict(component=component,handle=handle,**info))

            mm,mc,exact = replay_one(history,json.loads(payload),config,math_env,observe)
            max_mean,max_cov = max(max_mean,mm),max(max_cov,mc)
            totals['non_bitwise_states'] += int(not exact)
        assert histories == row['late_histories'] and steps == row['late_history_steps']
        totals.update(histories=histories,ci_steps=steps-histories)
    assert totals['histories'] == counts['late_histories']
    assert totals['ci_steps'] == counts['late_history_steps']-counts['late_histories']
    return dict(inputs=inputs,retained_states=counts['retained_states'],
                committed_state_charges=counts['committed_state_charges'],late_histories=totals['histories'],
                logical_late_ci_steps=totals['ci_steps'],nonpositive_logical_steps=totals['nonpositive'],
                positive_input_corrections_verified=totals['corrected_qr_match'],sampled_triggers=samples,
                non_bitwise_final_states=totals['non_bitwise_states'],max_abs_mean_error=max_mean,
                max_abs_covariance_error=max_cov,requires_recursive_replay=totals['nonpositive']>0,
                requires_roundoff_review=totals['non_bitwise_states']>0,formal_acceptance=False)


def main():
    if not __debug__ or sys.platform != 'linux' or sys.version_info[:2] != (3,12):
        raise RuntimeError('Use qualified Linux Python 3.12 with assertions enabled')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True,type=Path)
    parser.add_argument('--manifest-sha256',required=True)
    parser.add_argument('--charge-receipt',required=True,type=Path)
    parser.add_argument('--charge-receipt-sha256',required=True)
    parser.add_argument('--database',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    spec=read_pinned(args.manifest,args.manifest_sha256)
    receipt=read_pinned(args.charge_receipt,args.charge_receipt_sha256)
    assert receipt['manifest_sha256'] == args.manifest_sha256
    dbfile=args.database.resolve(strict=True)
    assert all(not Path(str(dbfile)+suffix).exists() for suffix in ('-shm','-wal','-journal'))
    assert dbfile.stat().st_size == spec['database']['bytes'] and file_sha(dbfile) == spec['database_sha256']
    env,blas,witnesses,physical=environment(Path(__file__).resolve().parent,PREFILTER)
    with closing(sqlite3.connect(dbfile.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        result=scan_resumed(db,spec,receipt,env,physical)
    assert file_sha(dbfile) == spec['database_sha256']
    result.update(unit=spec['case']['unit'],archive=spec['archive'],database_sha256=spec['database_sha256'],
                  manifest_sha256=args.manifest_sha256,charge_receipt_sha256=args.charge_receipt_sha256,
                  charge_task=receipt['task'],blas=blas,witnesses=witnesses)
    with args.output.open('x') as target:
        json.dump(result,target,allow_nan=False,sort_keys=True)
        target.write('\n')


if __name__=='__main__':
    main()
