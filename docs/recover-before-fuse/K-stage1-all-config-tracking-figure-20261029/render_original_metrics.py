"""Render all original first-stage tracking values; no scientific computation."""
import datetime
import hashlib
import json
import math
from pathlib import Path

import reportlab
from reportlab.graphics import renderSVG
from reportlab.graphics.charts.lineplots import ScatterPlot
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.graphics.widgets.markers import makeMarker
from reportlab.lib.colors import HexColor, white

HERE = Path(__file__).resolve().parent
TABLE = HERE.parent / 'K-stage1-component-table-20261027/stage1-thirteen-config-bound-component-table.json'
TABLE_SHA = 'c395ff9cf2a230f58219b5757d87f4d787619661bc354d7acd93ee043ac037d3'
METRICS = [
    ('HOTA', 'HOTA (%) | higher', 100),
    ('AssA', 'AssA (%) | higher', 100),
    ('DetA', 'DetA (%) | higher', 100),
    ('IDF1', 'IDF1 (%) | higher', 100),
    ('AMOTA', 'AMOTA (%) | higher', 100),
    ('AMOTP_m', 'AMOTP (m) | lower', 1),
    ('nusc_FP', 'FP | lower', 1),
    ('nusc_FN', 'FN | lower', 1),
    ('nusc_IDS', 'IDS | lower', 1),
    ('nusc_Frag', 'Frag | lower', 1),
]
METHODS = ['M0', 'M1', 'M2', 'M3', 'M4']
COLORS = {1337: '#286AA6', 2027: '#B36B21', 3407: '#6E7934', None: '#505864'}
MARKERS = {1337: 'Circle', 2027: 'Square', 3407: 'Diamond', None: 'Triangle'}
JITTER = {1337: -.16, 2027: 0, 3407: .16, None: 0}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def marker(kind, color, size=5.5):
    item = makeMarker(kind)
    item.size = size
    item.fillColor = HexColor(color)
    item.strokeColor = HexColor(color)
    item.strokeWidth = .8
    return item


def text(drawing, x, y, value, size=11, bold=False, color='#30343B'):
    drawing.add(String(x, y, value, fontName='Helvetica-Bold' if bold else 'Helvetica',
                       fontSize=size, fillColor=HexColor(color)))


def main():
    assert sha(TABLE) == TABLE_SHA
    table = json.loads(TABLE.read_bytes())
    rows = table['rows']
    assert len(rows) == 13 and len({r['run_id'] for r in rows}) == 13
    assert [r['run_id'] for r in rows if not r['strict_replay_pass']] == ['M3-seed-2027']
    assert all(r['frames'] == 3316 and r['sequences'] == 21 for r in rows)
    assert table['M3_seed2027_strict_failure_preserved']
    assert table['M3_qualified_statistical_inference'] is False
    assert len([r for r in rows if r['method'] == 'M1']) == 1
    for ref in table['source_file_readback']:
        path = Path(ref['path'])
        assert path.stat().st_size == ref['bytes'] and sha(path) == ref['sha256'], str(path)

    d = Drawing(1240, 670)
    d.add(Rect(0, 0, 1240, 670, fillColor=white, strokeColor=None))
    text(d, 45, 632, 'SPD exploratory validation: all original tracking results', 22, True)
    text(d, 45, 606, 'Car only | 21 sequences / 3,316 frames per run | 13 original configurations | no inferential summaries', 12)
    legends = [(45, 1337, 'Circle', 'Seed 1337'), (195, 2027, 'Square', 'Seed 2027'),
               (345, 3407, 'Diamond', 'Seed 3407'), (495, None, 'Triangle', 'M1: one deterministic run'),
               (765, 2027, 'Cross', '* M3 seed 2027: strict replay failed')]
    for x, seed, kind, label in legends:
        m = marker(kind, COLORS[seed], 7)
        m.x, m.y = x + 4, 582
        d.add(m)
        text(d, x + 17, 578, label, 11)

    plotted, panels = [], []
    for pos, (key, title, unit_scale) in enumerate(METRICS):
        col, row = pos % 5, pos // 5
        x, y = 82 + col * 239, 366 - row * 212
        text(d, x - 37, y + 157, title, 12, True)
        values = [r['values_original_raw_units'][key] * unit_scale for r in rows]
        spread = max(values) - min(values)
        pad = max(spread * .13, max(abs(v) for v in values) * .0002, 1e-8)
        rough = (max(values) - min(values) + 2 * pad) / 3
        power = 10 ** math.floor(math.log10(rough))
        step = next(k * power for k in [1, 2, 2.5, 5, 10] if k * power >= rough)
        low = math.floor((min(values) - pad) / step) * step
        high = math.ceil((max(values) + pad) / step) * step
        plot = ScatterPlot()
        plot.x, plot.y, plot.width, plot.height = x, y, 170, 140
        plot.leftPadding = plot.bottomPadding = 0
        plot.outerBorderOn = 0
        plot.xLabel = plot.yLabel = ''
        plot.lineLabelFormat = None
        plot.joinedLines = 0
        plot.data = []
        for i, r in enumerate(rows):
            original = r['values_original_raw_units'][key]
            displayed = original * unit_scale
            px = METHODS.index(r['method']) + JITTER[r['seed']]
            kind = 'Cross' if r['historical_descriptive_only'] else MARKERS[r['seed']]
            plot.data.append([(px, displayed)])
            plot.lines[i].symbol = marker(kind, COLORS[r['seed']], 7 if kind == 'Cross' else 5.5)
            plot.lines[i].strokeColor = HexColor(COLORS[r['seed']])
            plotted.append(dict(metric=key, run_id=r['run_id'], method=r['method'], seed=r['seed'],
                                original_value=original, display_value=displayed, unit_scale=unit_scale,
                                x_category_position=px, marker=kind, color=COLORS[r['seed']],
                                strict_replay_pass=r['strict_replay_pass'],
                                historical_descriptive_only=r['historical_descriptive_only']))
        xa, ya = plot.xValueAxis, plot.yValueAxis
        xa.valueMin, xa.valueMax, xa.valueSteps = -.5, 4.5, list(range(5))
        xa.labelTextFormat = lambda v: 'M3*' if v == 3 else f'M{int(v)}'
        xa.labels.fontName, xa.labels.fontSize, xa.labels.dy = 'Helvetica', 10, -5
        xa.strokeColor, xa.tickDown = HexColor('#A0A5AD'), 0
        xa.rangeRound = 'none'
        ya.valueMin, ya.valueMax = low, high
        ya.valueSteps = [low + i * step for i in range(round((high - low) / step) + 1)]
        ya.labels.fontName, ya.labels.fontSize, ya.labels.dx = 'Helvetica', 9.5, -5
        ya.labelTextFormat = ((lambda v: f'{v:,.0f}') if key.startswith('nusc_') else
                             (lambda v: f'{v:.3f}') if key == 'AMOTP_m' else (lambda v: f'{v:.1f}'))
        ya.visibleGrid, ya.gridStrokeWidth = True, .5
        ya.gridStrokeColor, ya.strokeColor = HexColor('#E2E6EB'), HexColor('#A0A5AD')
        ya.tickLeft, ya.rangeRound = 0, 'none'
        d.add(plot)
        panels.append(dict(metric=key, title=title, x=x, y=y, width=170, height=140,
                           x_min=-.5, x_max=4.5, y_min=low, y_max=high, y_step=step))

    footer = [
        '* The historical M3 seed-2027 values remain visible; they are not qualified replay results or evidence of an accepted M3 comparison.',
        "FP/FN/IDS/Frag use each run's original nuScenes max-MOTA recall threshold; thresholds can differ across runs.",
        'Separate panel y-scales; x jitter separates seeds only. No averages, uncertainty intervals, or fitted lines are shown.',
        'Seen SPD validation is exploratory. These observations do not establish recovery benefit or complete the A-K paper evidence.',
    ]
    for i, line in enumerate(footer):
        text(d, 45, 85 - i * 18, line, 10.5, color='#505864')
    output = HERE / 'SPD-all13-original-tracking-values.svg'
    assert not output.exists()
    renderSVG.drawToFile(d, str(output))
    proof = dict(at=datetime.datetime.now().astimezone().isoformat(),
                 entry_sha256=sha(__file__), source_table=dict(path=str(TABLE), sha256=sha(TABLE)),
                 source_files_full_sha_read_back=table['source_file_readback'],
                 renderer='ReportLab standard ScatterPlot', renderer_version=reportlab.Version,
                 output=dict(path=str(output), bytes=output.stat().st_size, sha256=sha(output)),
                 plotted_points=plotted, panels=panels, point_count=len(plotted), metric_count=10,
                 original_config_count=13, historical_unqualified_points=10,
                 all_seeds_and_negative_results_preserved=True, scientific_metrics_recomputed=False,
                 bootstrap_executed=False, model_executed=False, visual_QA_complete=False,
                 full_K_accepted=False, full_A_K_complete=False, publication_performed=False)
    with (HERE / 'figure-source-manifest.json').open('x') as f:
        f.write(json.dumps(proof, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'output': str(output), 'points': len(plotted), 'source_files': len(table['source_file_readback']),
                      'scientific_execution': False, 'full_A_K_complete': False}))


if __name__ == '__main__':
    main()
