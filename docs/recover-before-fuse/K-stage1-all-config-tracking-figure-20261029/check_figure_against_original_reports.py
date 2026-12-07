"""Check original report scalars and actual SVG marker geometry; never evaluate a tracker."""
import collections
import datetime
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
TABLE = HERE.parent / 'K-stage1-component-table-20261027/stage1-thirteen-config-bound-component-table.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ref(path):
    path = Path(path)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def main():
    table = json.loads(TABLE.read_bytes())
    manifest_path = HERE / 'figure-source-manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    assert sha(TABLE) == manifest['source_table']['sha256'] == 'c395ff9cf2a230f58219b5757d87f4d787619661bc354d7acd93ee043ac037d3'
    assert sha(HERE / 'render_original_metrics.py') == manifest['entry_sha256']
    svg, png = HERE / 'SPD-all13-original-tracking-values.svg', HERE / 'SPD-all13-original-tracking-values.png'
    assert sha(svg) == manifest['output']['sha256']
    original_reports, files_checked = {}, []
    for bound in table['source_file_readback']:
        p = Path(bound['path'])
        assert p.stat().st_size == bound['bytes'] and sha(p) == bound['sha256']
        files_checked.append(bound)
        if p.name == 'report.json':
            original_reports[p.parent.name] = json.loads(p.read_bytes())
    assert len(original_reports) == 13 and len(files_checked) == 65
    raw_by_run = {}
    for run_id, report in original_reports.items():
        assert report['coverage']['sequences'] == 21 and report['coverage']['frames'] == 3316
        native = report['primary_car']['nuscenes']
        track = report['primary_car']['trackeval']
        values = {k: track[k] for k in ('HOTA', 'AssA', 'DetA', 'IDF1')}
        values.update(dict(AMOTA=native['amota'], AMOTP_m=native['amotp'], nusc_FP=native['fp'],
                           nusc_FN=native['fn'], nusc_IDS=native['ids'], nusc_Frag=native['frag']))
        raw_by_run[run_id] = values
    points = manifest['plotted_points']
    assert len(points) == 130 and len({(p['run_id'], p['metric']) for p in points}) == 130
    assert {p['run_id'] for p in points} == set(raw_by_run)
    assert all(v == 10 for v in collections.Counter(p['run_id'] for p in points).values())
    for p in points:
        assert p['original_value'] == raw_by_run[p['run_id']][p['metric']]
        scale = 100 if p['metric'] in ('HOTA', 'AssA', 'DetA', 'IDF1', 'AMOTA') else 1
        assert p['unit_scale'] == scale and p['display_value'] == p['original_value'] * scale
        failed = p['run_id'] == 'M3-seed-2027'
        assert p['historical_descriptive_only'] == failed and p['strict_replay_pass'] == (not failed)
        assert (p['marker'] == 'Cross') == failed
    root = ET.fromstring(svg.read_bytes())
    parents = {child: parent for parent in root.iter() for child in parent}
    actual = []
    for element in root.iter():
        tag = element.tag.split('}')[-1]
        if 'stroke-width: 0.8;' not in element.get('style', ''):
            continue
        if tag == 'circle':
            cx, cy = float(element.get('cx')), float(element.get('cy'))
            kind = 'Circle'
        elif tag == 'rect':
            cx = float(element.get('x')) + float(element.get('width')) / 2
            cy = float(element.get('y')) + float(element.get('height')) / 2
            kind = 'Square'
        elif tag == 'polygon':
            coordinates = [tuple(map(float, item.split())) for item in element.get('points').split(',')]
            assert len(coordinates) in (3, 4, 12)
            kind = {3: 'Triangle', 4: 'Diamond', 12: 'Cross'}[len(coordinates)]
            xs, ys = zip(*coordinates)
            cx = (min(xs) + max(xs)) / 2
            cy = sum(ys) / 3 if len(ys) == 3 else (min(ys) + max(ys)) / 2
        else:
            raise AssertionError(tag)
        if cy > 550:  # Legend symbols are above all ten plot panels.
            continue
        ancestor = element
        transforms = []
        while ancestor in parents:
            ancestor = parents[ancestor]
            transform = ancestor.get('transform', '').strip()
            if transform:
                transforms.append(transform)
        assert all(t in ('scale(1,-1) translate(0,-670)', 'translate(0,0)', 'translate(0, 0)') for t in transforms), transforms
        actual.append(dict(x=cx, y=cy, marker=kind))
    assert len(actual) == 130
    panels = {p['metric']: p for p in manifest['panels']}
    position_checks = []
    unused = set(range(len(actual)))
    for p in points:
        panel = panels[p['metric']]
        methods = ['M0', 'M1', 'M2', 'M3', 'M4']
        jitter = {1337: -.16, 2027: 0, 3407: .16, None: 0}[p['seed']]
        assert p['x_category_position'] == methods.index(p['method']) + jitter
        x = panel['x'] + (p['x_category_position'] - panel['x_min']) * panel['width'] / (panel['x_max'] - panel['x_min'])
        y = panel['y'] + (p['display_value'] - panel['y_min']) * panel['height'] / (panel['y_max'] - panel['y_min'])
        assert panel['y'] <= y <= panel['y'] + panel['height']
        candidates = [i for i in unused if actual[i]['marker'] == p['marker'] and
                      abs(actual[i]['x'] - x) < .001 and abs(actual[i]['y'] - y) < .001]
        assert len(candidates) == 1, (p, candidates)
        i = candidates[0]
        unused.remove(i)
        position_checks.append(dict(run_id=p['run_id'], metric=p['metric'],
                                    max_svg_rounding_error_points=max(abs(actual[i]['x'] - x), abs(actual[i]['y'] - y))))
    assert not unused
    texts = [e.text or '' for e in root.iter() if e.tag.endswith('text')]
    assert sum(t == 'M3*' for t in texts) == 10
    for phrase in ['strict replay failed', 'one deterministic run', 'max-MOTA recall threshold',
                   'Separate panel y-scales', 'Seen SPD validation is exploratory']:
        assert any(phrase in t for t in texts), phrase
    with Image.open(png) as image:
        assert image.size == (1240, 670)
        preview_size = image.size
    result = dict(at=datetime.datetime.now().astimezone().isoformat(),
                  checker=ref(__file__), renderer=ref(HERE / 'render_original_metrics.py'),
                  source_table=ref(TABLE), manifest=ref(manifest_path), outputs=[ref(svg), ref(png)],
                  original_source_files=files_checked, original_reports_directly_read=13,
                  raw_scalars_exactly_equal_original_reports=130, actual_svg_markers_verified=130,
                  position_checks=position_checks,
                  svg_coordinate_tolerance_points=.001,
                  svg_tolerance_is_graphic_serialization_only_not_scientific_tolerance=True,
                  original_numerical_tolerances_unchanged=True, preview_size=preview_size,
                  historical_failed_configuration_preserved=True,
                  M1_one_deterministic_run_no_invented_SD=True,
                  no_average_confidence_interval_or_fitted_line=True,
                  scientific_metrics_or_bootstrap_executed=False, full_A_K_complete=False)
    with (HERE / 'figure-original-source-and-svg-readback.json').open('x') as f:
        f.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'original_reports': 13, 'exact_original_scalars': 130,
                      'actual_svg_markers_verified': 130, 'source_files_SHA': len(files_checked),
                      'max_graphic_rounding_error_points': max(p['max_svg_rounding_error_points'] for p in position_checks)}))


if __name__ == '__main__':
    main()
