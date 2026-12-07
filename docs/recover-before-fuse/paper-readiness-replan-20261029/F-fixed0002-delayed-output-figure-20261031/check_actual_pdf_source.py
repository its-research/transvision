"""Check the actual PDF labels/cells against source data; visual QA is separate."""
from pathlib import Path
import hashlib
import json
import pdfplumber
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent


def ref(path):
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def main():
    pdf = HERE/'output/pdf/fixed0002-delayed-output-and-history-guards.pdf'
    data = json.loads((HERE/'figure-source-data.json').read_bytes())
    assert len(PdfReader(pdf).pages) == 1
    with pdfplumber.open(pdf) as document:
        page = document.pages[0]
        assert (page.width, page.height) == (495, 410)
        text = page.extract_text()
        for expected in ['28 = 28', '34 vs 38', '2 common tracks differ in mean,',
                         'the C39 effect is not isolated.', 'No GT matching.',
                         'C38 guard', 'C39 guard', 'Membership only; no replay']:
            assert expected in text, expected
        xs = [16, 79, 142, 216, 287, 479]
        table = []
        for row in range(4):
            y0 = 410-(154-18-row*17)
            table.append([page.crop((xs[col], y0, xs[col+1], y0+17)).extract_text() or ''
                          for col in range(5)])
        expected = [['on' if r['keep_C38'] else 'off', 'on' if r['keep_C39'] else 'off',
                     'IN' if r['recorded_main_class_in_history_support'] else 'OUT',
                     'IN' if r['recorded_off_class_in_history_support'] else 'OUT'] for r in data['matrix']]
        assert [r[:4] for r in table] == expected
        assert all(0 <= c['x0'] < c['x1'] <= 495 and 0 <= c['top'] < c['bottom'] <= 410
                   for c in page.chars)
        result = dict(kind='actual_delayed_case_vector_PDF_source_cell_readback_v1',
            PDF=ref(pdf), entry=ref(Path(__file__)), source_data=ref(HERE/'figure-source-data.json'),
            pages=1, page_size_points=[495, 410], table_cells=table,
            all16_membership_cells_match_source=True,
            original_guard_on_off_labels_unambiguous=True,
            counts28_28_34_38_and_two_changed_common_tracks_match=True,
            observation_and_causal_quality_limits_present=True,
            all_glyph_boxes_within_page=True, visual_inspection_still_required=True,
            scientific_or_numeric_acceptance_added=False)
    with (HERE/'actual-PDF-source-readback.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(actual_pdf_cells_checked=16, source_counts_passed=True,
                         causal_quality_limits_present=True, visual_inspection_pending=True)))


if __name__ == '__main__':
    main()
