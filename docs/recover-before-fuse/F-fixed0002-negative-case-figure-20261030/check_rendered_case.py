"""Check actual PDF marks/text against original accepted reports."""
from pathlib import Path
import datetime
import hashlib
import json

from pypdf import PdfReader
from pypdf.generic import ContentStream

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'F-fixed0002-event3-support-enumeration-20261029'


def ref(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def main():
    finite = SOURCE/'fixed0002-event3-exact-support-and-claim-scope.json'
    state_path = SOURCE/'selected-state-and-current-emission-byte-equivalence.json'
    assert ref(finite)['sha256'] == 'd1fc82c3e675be1c760c22821d933f0b94b8010a0fcb01fc856501004b69859a'
    assert ref(state_path)['sha256'] == '7e9da4f19977065f4e143fa72046d9dfe41b0690d09376aa363394521c337b6b'
    source = json.loads(finite.read_bytes())
    states = json.loads(state_path.read_bytes())
    pdf = HERE/'fixed0002-history-and-current-output.pdf'
    reader = PdfReader(pdf)
    assert len(reader.pages) == 1
    page = reader.pages[0]
    assert [float(page.mediabox.width), float(page.mediabox.height)] == [540, 330]
    assert not page.get('/Annots')
    assert not page['/Resources'].get('/XObject')  # Vector marks and selectable text.
    content = ContentStream(page.get_contents(), reader)
    color, position = None, None
    cells, roots = {}, {}
    for operands, operator in content.operations:
        if operator == b'rg':
            color = [float(x) for x in operands]
        elif operator == b'Tm':
            position = [float(x) for x in operands]
        elif operator == b'Tj' and position is not None:
            value = str(operands[0])
            if position[4] == 18 and len(value) == 4 and value.isdecimal():
                row = round((220-position[5])/12)
                assert row not in roots
                roots[row] = [int(char) for char in value]
        elif operator == b're':
            x, y, w, h = map(float, operands)
            assert w == h == 9
            col = [119, 176, 234].index(x+4.5)
            row = round((217-y)/12)
            assert 0 <= row < 10 and (row, col) not in cells
            assert color is not None
            cells[(row, col)] = any(abs(c-1) > 1e-6 for c in color)
    assert len(roots) == 10 and len(cells) == 30
    for i, row in enumerate(source['class_mass_table']):
        assert roots[i] == row['roots']
        assert [cells[(i,j)] for j in range(3)] == [True, row['allowed_during_off_event2'], row['allowed_at_next_off_boundary']]
    text = page.extract_text()
    for required in ['support (10)', 'support (7)', 'event 3 (1)', 'seed 3407',
                     'sequence 0002', 'event 3', '35-node merged component',
                     'not a same-prestate single-event causal intervention',
                     'Physical occlusion and tracking-quality benefit are unproven']:
        assert required in text, required
    assert text.count('2,104 bytes') == text.count('28 predictions') == 2
    for sha in [states['sides']['main']['stored_prefix_state_payload_sha256'], source['current_prediction_sha256']]:
        assert text.count(sha[:10]+'...') == 2
    data = json.loads((HERE/'figure-reviewed-data.json').read_bytes())
    assert data['allowed_counts'] == [sum(cells[(i,j)] for i in range(10)) for j in range(3)] == [10,7,1]
    assert data['predictions_each'] == states['sides']['main']['emitted_predictions'] == states['sides']['off']['emitted_predictions']
    caption = (HERE/'figure-caption.tex').read_text()
    assert all(value in caption for value in ['12 legal parent assignments', '10 identity classes', '35-node merged component', 'not a same-prestate single-event causal intervention', 'remain unproven'])
    proof = dict(at=datetime.datetime.now().astimezone().isoformat(), checker=ref(__file__),
                 PDF=ref(pdf), source_reports=[ref(finite),ref(state_path)],
                 reviewed_data=ref(HERE/'figure-reviewed-data.json'), caption=ref(HERE/'figure-caption.tex'),
                 actual_PDF_vector_cells_checked=30, actual_PDF_root_labels_checked=10,
                 actual_PDF_text_scope_checked=True, original_count_and_SHA_labels_checked=True,
                 physical_or_quality_gain_claimed=False, original_reports_recomputed=False,
                 scientific_acceptance_added=False, pixel_visual_inspection_still_required=True)
    with (HERE/'rendered-PDF-source-readback.json').open('x') as stream:
        json.dump(proof,stream,indent=2); stream.write('\n')
    print(json.dumps(dict(actual_PDF_cells=30, source_classes=10, counts=[10,7,1], original_state_and_prediction_labels_match=True)))


if __name__ == '__main__':
    main()
