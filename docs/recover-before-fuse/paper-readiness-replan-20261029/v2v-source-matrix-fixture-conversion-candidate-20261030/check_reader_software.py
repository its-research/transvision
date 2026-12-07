"""Small serialization controls; no original dataset or geometry execution."""
import ast
import copy
import datetime
import hashlib
import json
from pathlib import Path
import independent_readback as reader


def main():
    checks = []
    sample = [{'track_id': 0, 'class_label': 'vehicle',
               'box_hwlxyzry': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0],
               'bbox_2d': [0, 0, 0, 0], 'score': 0.5}]
    reader.exact_objects(copy.deepcopy(sample), sample)
    reader.exact_objects([], [])
    checks.extend(['identical_objects_accepted', 'empty_frame_accepted'])
    mutations = []
    for name, field, value in [('identity', 'track_id', 1), ('class', 'class_label', 'Car'),
                                ('score', 'score', 0.5000000000000001)]:
        row = copy.deepcopy(sample)
        row[0][field] = value
        mutations.append((name, row))
    row = copy.deepcopy(sample)
    row[0]['box_hwlxyzry'][0] = 1.0000000000000002
    mutations.append(('one_ULP_geometry', row))
    mutations.append(('lost_object', []))
    row = copy.deepcopy(sample)
    row[0]['box_hwlxyzry'][0] = float('nan')
    mutations.append(('nonfinite_geometry', row))
    row = copy.deepcopy(sample)
    row[0]['extra'] = True
    mutations.append(('extra_field', row))
    for name, actual in mutations:
        try:
            reader.exact_objects(actual, sample)
        except ValueError:
            checks.append(name + '_rejected')
        else:
            raise AssertionError(name)
    source = Path(reader.__file__).read_text()
    tree = ast.parse(source)
    forbidden = {'convert', 'run_once', 'derive_convert', 'load_geometry', 'evaluate', 'load_native'}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, 'attr', '')
            assert name not in forbidden, name
    checks.append('independent_reader_does_not_call_candidate_or_original_conversion_or_metrics')
    result = {'kind': 'v2v_fixture_reader_software_controls_v1',
              'at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
              'checks': checks, 'original_pose_geometry_model_or_metric_calls': 0,
              'scientific_acceptance': False,
              'reader': {'path': str(Path(reader.__file__).resolve()),
                         'sha256': hashlib.sha256(source.encode()).hexdigest()}}
    output = Path(__file__).with_name('reader-software-controls-' + datetime.datetime.now().strftime('%Y%m%dT%H%M%S') + '.json')
    with output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'path': str(output), 'software_checks': len(checks), 'scientific_acceptance': False}))


if __name__ == '__main__':
    main()
