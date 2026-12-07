"""Render accepted diagnostic reports only; no replay or scientific oracle."""
from pathlib import Path
import datetime
import hashlib
import json

import reportlab
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, white
from reportlab.pdfbase.pdfmetrics import stringWidth

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'F-fixed0002-event3-support-enumeration-20261029'
PINS = {
    'fixed0002-event3-exact-support-and-claim-scope.json': 'd1fc82c3e675be1c760c22821d933f0b94b8010a0fcb01fc856501004b69859a',
    'independent-support-enumeration-readback.json': '8b0b1bfd8ad308d9a8623cf16c3e73d39ee5b6e29d19c01fc0dc5f467d38c03e',
    'selected-state-and-current-emission-byte-equivalence.json': '7e9da4f19977065f4e143fa72046d9dfe41b0690d09376aa363394521c337b6b',
}
BLUE, GOLD, INK, GRAY = '#286AA6', '#B36B21', '#242830', '#656B73'
W, H = 540, 330


def ref(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def main():
    sources = {name: ref(SOURCE / name) for name in PINS}
    assert all(sources[name]['sha256'] == expected for name, expected in PINS.items())
    report = json.loads((SOURCE / next(iter(PINS))).read_bytes())
    state = json.loads((SOURCE / 'selected-state-and-current-emission-byte-equivalence.json').read_bytes())
    assert report['sequence'] == state['sequence'] == '0002'
    assert report['event'] == state['event'] == 3
    assert report['legal_identity_classes'] == len(report['class_mass_table']) == 10
    assert report['raw_parent_assignments'] == report['legal_parent_assignments'] == 12
    assert report['same_prestate_single_event_intervention_proven'] is False
    assert state['complete_current_emitted_prediction_bytes_equal'] is True
    assert state['stored_prefix_state_payload_bytes_equal'] is True
    assert state['current_output_recovery_or_quality_gain'] is False
    assert state['full_F_or_A_K_accepted'] is False
    sides = state['sides']
    assert sides['main']['emitted_predictions'] == sides['off']['emitted_predictions'] == 28
    assert sides['main']['stored_prefix_state_bytes'] == sides['off']['stored_prefix_state_bytes'] == 2104
    assert sides['main']['stored_prefix_state_payload_sha256'] == sides['off']['stored_prefix_state_payload_sha256']
    assert state['finite_support_report_sha256'] == sources[next(iter(PINS))]['sha256']
    assert state['independent_readback_sha256'] == PINS['independent-support-enumeration-readback.json']
    projected = {side: report['actual_output_class_projections'][side]['previous_local_roots'] for side in sides}
    for side in sides:
        assert sides[side]['class_sha256'] == report['actual_output_class_projections'][side]['current_output_class_sha256']
    rows = [dict(roots=row['roots'], allowed=[True, row['allowed_during_off_event2'],
                row['allowed_at_next_off_boundary']], selected_by=[side for side in sides if row['roots'] == projected[side]])
            for row in report['class_mass_table']]
    totals = [sum(row['allowed'][column] for row in rows) for column in range(3)]
    assert totals == [10, report['off_classes_during_event2'], report['off_predecessor_classes_allowed_at_event3']] == [10, 7, 1]
    assert projected['main'] == [0, 1, 0, 0] and projected['off'] == [0, 1, 0, 3]

    output = HERE / 'fixed0002-history-and-current-output.pdf'
    assert not output.exists()
    c = canvas.Canvas(str(output), pagesize=(W, H), invariant=1, pageCompression=1)
    c.setTitle('Fixed train diagnostic: history classes and current emitted bytes')
    c.setAuthor('Recover Before Fuse experiment evidence')
    labels = []

    def text(x, y, value, size=8.5, font='Helvetica', color=INK):
        width = stringWidth(value, font, size)
        assert 12 <= x and x + width <= W - 12, (value, x, width)
        assert 8 <= y and y + size <= H - 8
        c.setFillColor(HexColor(color)); c.setFont(font, size); c.drawString(x, y, value)
        labels.append(dict(text=value, x=x, y=y, width=width, font=font, size=size))

    def centered(x, y, value, size=8.5, font='Helvetica', color=INK):
        text(x-stringWidth(value, font, size)/2, y, value, size, font, color)

    def cell(x, y, allowed, color):
        c.setLineWidth(.7); c.setStrokeColor(HexColor(color if allowed else '#9AA0A8'))
        c.setFillColor(HexColor(color) if allowed else white)
        c.rect(x-4.5, y-3, 9, 9, stroke=1, fill=1)
        if allowed:
            c.setStrokeColor(white); c.line(x-2.5, y+1, x-.5, y-1); c.line(x-.5, y-1, x+3, y+3.5)
        else:
            c.setStrokeColor(HexColor('#656B73')); c.line(x-2.5, y-1, x+2.5, y+4); c.line(x-2.5, y+4, x+2.5, y-1)

    text(16, 310, 'Historical class recovery with unchanged current output', 12, 'Helvetica-Bold')
    text(16, 295, 'Fixed SPD train diagnostic | seed 3407 | sequence 0002 | event 3', 8.5, color=GRAY)
    text(16, 272, '(a) Four-node predecessor support', 10, 'Helvetica-Bold')
    text(292, 272, '(b) Original event-3 artifacts', 10, 'Helvetica-Bold')
    c.setStrokeColor(HexColor('#C9CDD2')); c.setLineWidth(.6); c.line(270, 82, 270, 278)
    text(18, 246, 'Root class', 8, 'Helvetica-Bold')
    centers = [119, 176, 234]
    for x, first, second in zip(centers, ['Exact legal', 'Off event 2', 'Off boundary'], ['support (10)', 'support (7)', 'event 3 (1)']):
        centered(x, 250, first, 7.7, 'Helvetica-Bold')
        centered(x, 239, second, 7.7)
    for i, row in enumerate(rows):
        y = 220-i*12
        text(18, y, ''.join(map(str, row['roots'])), 9, 'Courier')
        if row['selected_by']:
            side = row['selected_by'][0]
            text(49, y+.5, 'main e3' if side == 'main' else 'off e3', 7.2, color=BLUE if side == 'main' else GOLD)
        for j, value in enumerate(row['allowed']):
            cell(centers[j], y, value, BLUE if j == 0 else GOLD)
    text(18, 89, 'Filled check: allowed; open cross: excluded.', 7.5, color=GRAY)
    text(18, 77, 'Roots use the four-node local identity labels.', 7.5, color=GRAY)

    mx, ox = 383, 480
    centered(mx, 249, 'Main', 9, 'Helvetica-Bold', BLUE)
    centered(ox, 249, 'Recovery off', 9, 'Helvetica-Bold', GOLD)
    text(292, 231, 'Selected historical class', 8.1, 'Helvetica-Bold')
    centered(mx, 214, '0100', 11, 'Courier-Bold', BLUE)
    centered(ox, 214, '0103', 11, 'Courier-Bold', GOLD)
    text(292, 192, 'Stored current prefix state', 8.1, 'Helvetica-Bold')
    for x in [mx, ox]:
        centered(x, 176, '2,104 bytes', 9)
        centered(x, 163, sides['main']['stored_prefix_state_payload_sha256'][:10]+'...', 7.2, 'Courier')
    text(292, 140, 'Complete current emitted predictions', 8.1, 'Helvetica-Bold')
    for x in [mx, ox]:
        centered(x, 124, '28 predictions', 9)
        centered(x, 111, report['current_prediction_sha256'][:10]+'...', 7.2, 'Courier')
    text(292, 87, 'State payload and prediction bytes are identical.', 8.1, 'Helvetica-Bold')

    text(16, 51, 'Only the four-node predecessor is enumerated; the 35-node merged component is not.', 8, color=GRAY)
    text(16, 37, 'Full search supports differ: this is not a same-prestate single-event causal intervention.', 8, color=GRAY)
    text(16, 23, 'Physical occlusion and tracking-quality benefit are unproven. SHA labels are abbreviations.', 8, color=GRAY)
    c.showPage(); c.save()
    data = dict(scope='Already accepted fixed-case reports, rendered without new replay or numerical oracle',
                sequence='0002', event=3, seed=3407, roots_encoding='four local identity labels, in original node order',
                rows=rows, allowed_counts=totals, selected_predecessor_roots=projected,
                state_bytes_each=2104, predictions_each=28,
                current_state_payload_sha256=sides['main']['stored_prefix_state_payload_sha256'],
                current_prediction_sha256=report['current_prediction_sha256'])
    with (HERE/'figure-reviewed-data.json').open('x') as stream:
        json.dump(data, stream, indent=2); stream.write('\n')
    manifest = dict(at=datetime.datetime.now().astimezone().isoformat(), entry=ref(__file__),
                    source_reports=sources, reviewed_data=ref(HERE/'figure-reviewed-data.json'), output=ref(output),
                    renderer='ReportLab vector PDF', renderer_version=reportlab.Version,
                    page_points=[W,H], text_labels=labels, categorical_matrix_cells=30,
                    scientific_oracle_recomputed=False, tracking_metrics_recomputed=False,
                    new_model_or_replay_run=False, current_output_gain_proven=False,
                    full_F_accepted=False, full_A_K_complete=False, visual_QA_complete=False)
    with (HERE/'figure-source-manifest.json').open('x') as stream:
        json.dump(manifest, stream, indent=2); stream.write('\n')
    print(json.dumps(dict(output=str(output), matrix_rows=10, matrix_cells=30,
                          allowed_counts=totals, current_predictions_each=28, new_scientific_execution=False)))


if __name__ == '__main__':
    main()
