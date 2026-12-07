"""Read preserved first-frame diagnostics; no model, fusion or replay execution."""
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OLD = Path('/Volumes/Data/test/recover-before-fuse/artifacts/rbf-stage1-all-thirteen-full-stream-provenance-20261006T170240089706Z/streams/mechanism/first/M3-seed-2027/diagnostics.jsonl.gz')
NEW = Path('/Volumes/Data/test/recover-before-fuse/M3-controlled-replay-20261021/M3-seed2027-controlled-preserved-plan-20261021/M3-seed-2027/diagnostics.jsonl.gz')
PINS = ['798f895a5e30ff2f752353c46770d5e1c1f3889e501d2a2e41982210cd6e9469',
        '9ed3e4eca3755dfbd2dd310afe0029bbaff1fb401bee6e04c13c8579b5f4a666']


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(1024 ** 2), b''):
            h.update(data)
    return h.hexdigest()


def differences(a, b, path=''):
    if type(a) is type(b) and a == b:
        return []
    if isinstance(a, dict) and isinstance(b, dict):
        assert set(a) == set(b), 'schema changed'
        return [row for key in sorted(a) for row in differences(a[key], b[key], path + '/' + key)]
    if isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), 'array size changed'
        return [row for i, (x, y) in enumerate(zip(a, b)) for row in differences(x, y, path + '/' + str(i))]
    return [dict(path=path, original=a, current=b)]


def main():
    records, inputs = [], []
    for path, expected in zip((OLD, NEW), PINS):
        assert sha(path) == expected
        with gzip.open(path, 'rb') as stream:
            raw = next(stream)
        records.append(json.loads(raw))
        inputs.append(dict(path=str(path), archive_sha256=expected,
                           first_line_sha256=hashlib.sha256(raw).hexdigest()))
    a, b = records
    assert (a['sequence_id'], a['frame_id']) == (b['sequence_id'], b['frame_id']) == ('0003', '000870')
    assert a['previous_diagnostic_commit_sha256'] == b['previous_diagnostic_commit_sha256'] == '0' * 64
    for record in records:
        body = {k: v for k, v in record.items() if k != 'diagnostic_commit_sha256'}
        raw = json.dumps(body, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        assert hashlib.sha256(raw).hexdigest() == record['diagnostic_commit_sha256']
    assert a['source_records'] == b['source_records']
    for field in ('source_cache_sha256', 'plan_sha256', 'association_frame_sha256', 'prediction_commit_sha256'):
        assert a[field] == b[field], field
    delta = differences(a, b)
    allowed = ('/diagnostic_commit_sha256', '/nodes/14/components/1/', '/nodes/14/components/2/')
    assert all(any(d['path'] == prefix or d['path'].startswith(prefix) for prefix in allowed) for d in delta)
    components = []
    for index in (1, 2):
        component = a['nodes'][14]['components'][index]
        assert component['kind'] == 'cross_source_ci'
        components.append(dict(hypothesis_index=index, weight=component['weight'],
                               partner_selected_index=component['partner_selected_index'],
                               original_covariance_sha256=component['covariance_sha256'],
                               current_covariance_sha256=b['nodes'][14]['components'][index]['covariance_sha256']))
    admission = json.loads((HERE / 'M3-full-input-and-original-output-readback-20261021.json').read_text())
    files = {}
    for name in ('fusion.py', 'tracking_v2.py', 'tracking_mechanisms_v2.py'):
        source = ROOT / 'transvision/models/event_track_v2x' / name
        expected = next(row['sha256'] for row in admission['source_checkpoint_and_metadata'] if row['path'].endswith('/' + name))
        assert sha(source) == expected
        files[str(source)] = expected
    result = dict(checked_at=datetime.now(timezone.utc).isoformat(), inputs=inputs,
                  sequence_id=a['sequence_id'], frame_id=a['frame_id'],
                  first_frame_source_records_exact=True,
                  full_source_covariances_bound_by_equal_canonical_SHA=True,
                  association_frame_exact=True, first_frame_prediction_commit_exact=True,
                  nodes=len(a['nodes']), differing_components=components,
                  first_frame_leaf_differences=delta, frozen_source_sha256=files,
                  localization='First observed difference lies inside two cross_source_ci components of node14, after identical recorded source states and associations and before temporal tracking. This identifies an operation boundary, not a numerical-library root cause.',
                  historical_yaw_probe_not_sufficient_for_current_failure=True,
                  next_required='Controlled CI diagnosis in a qualified CPU environment should bind full9x9 source covariance inputs, fixed ci_weight, NumPy/BLAS/LAPACK builds and dispatch, then compare intermediate inverses/matvecs and original candidate outputs. Any additional full failed replay remains subject to its explicit retry authorization gate.',
                  full_covariance_matrices_in_this_diagnostic=False,
                  historical_producer_environment_proven=False, root_cause_proven=False,
                  strict_byte_acceptance=False, tolerance_changed=False,
                  new_experiment_executed=False, teacher_or_scorer_modified=False)
    output = HERE / 'M3-current-first-divergence-localization-20261021.json'
    with output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('first_frame_leaf_differences', 'frozen_source_sha256', 'inputs')}))


if __name__ == '__main__':
    main()
