"""Source-bound vector figure. Recorded classes and outputs, no new experiment."""
from pathlib import Path
import hashlib
import json
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, white

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    data = json.loads((HERE/'figure-source-data.json').read_bytes())
    for pin in data['sources'].values():
        path = Path(pin['path'])
        assert path.stat().st_size == pin['bytes'] and sha(path) == pin['sha256']
    assert [r['recorded_main_class_in_history_support'] for r in data['matrix']] == [True, False, False, False]
    assert data['observed']['event3']['main_predictions'] == data['observed']['event3']['off_predictions'] == 28
    assert [data['observed']['event4'][k] for k in ['main_predictions', 'off_predictions']] == [34, 38]
    out = HERE/'output/pdf'
    out.mkdir(parents=True, exist_ok=True)
    path = out/'fixed0002-delayed-output-and-history-guards.pdf'
    assert not path.exists()
    width, height = 495, 410
    c = canvas.Canvas(str(path), pagesize=(width, height), pageCompression=1, invariant=1)
    c.setTitle('Fixed0002: delayed output divergence and historical-support membership')
    c.setAuthor('Recover Before Fuse evidence audit')
    c.setSubject('Observed sealed train prefix; no isolated causal or GT quality claim')
    ink = HexColor('#17252f')
    muted = HexColor('#475965')
    teal = HexColor('#006b70')
    rust = HexColor('#9a431f')
    edge = HexColor('#a9b6bc')

    def text(x, y, value, size=9, bold=False, color=ink):
        c.setFillColor(color)
        c.setFont('Helvetica-Bold' if bold else 'Helvetica', size)
        c.drawString(x, y, value)

    def centered(x, y, value, size=9, bold=False, color=ink):
        c.setFillColor(color)
        c.setFont('Helvetica-Bold' if bold else 'Helvetica', size)
        c.drawCentredString(x, y, value)

    text(16, 388, 'Equal current outputs, then delayed divergence', 13.5, True)
    text(16, 372, 'SPD train / seed3407 / sequence0002 / original sealed events3-4', 8.6, color=muted)
    text(16, 348, 'A  Observed sequence - causal effect is not isolated', 10, True)
    for x, w in [(16, 217), (263, 216)]:
        c.setFillColor(HexColor('#f7f9f9'))
        c.setStrokeColor(edge)
        c.setLineWidth(0.6)
        c.roundRect(x, 206, w, 126, 5, fill=1, stroke=1)
    text(29, 315, 'Event3 / frame000413', 10, True)
    text(29, 296, 'C39 selected history classes differ', 8.8)
    centered(124.5, 270, '28 = 28', 23, True, teal)
    text(44, 252, 'main', 8.6, color=muted)
    text(134, 252, 'recovery-off', 8.6, color=muted)
    text(29, 229, 'All emitted prediction bytes match.', 8.8)
    text(29, 217, 'History difference alone is insufficient.', 8.1, color=muted)
    text(276, 315, 'Event4 / frame000414', 10, True)
    text(276, 296, 'C38 + C39 merge into C40', 8.8)
    centered(371, 270, '34 vs 38', 23, True, rust)
    text(293, 252, 'main', 8.6, color=muted)
    text(388, 252, 'recovery-off', 8.6, color=muted)
    text(276, 229, '2 common tracks differ in mean,', 8.8)
    text(276, 217, 'covariance and score.', 8.8)
    c.setStrokeColor(muted)
    c.setFillColor(muted)
    c.setLineWidth(0.9)
    c.line(239, 278, 256, 278)
    p = c.beginPath()
    p.moveTo(256, 278)
    p.lineTo(251, 281)
    p.lineTo(251, 275)
    p.close()
    c.drawPath(p, stroke=0, fill=1)
    centered(247.5, 288, 'next', 6.8, color=muted)
    c.setFillColor(HexColor('#fff3df'))
    c.setStrokeColor(HexColor('#c7aa77'))
    c.roundRect(16, 181, 463, 18, 3, fill=1, stroke=1)
    text(23, 187, 'C39 history persists, but C38 also changes: the C39 effect is not isolated.', 8.5)
    text(16, 165, 'B  Historical-support membership of recorded event4 classes', 10, True)
    xs = [16, 79, 142, 216, 287, 479]
    top, header, rowh = 154, 18, 17
    c.setFillColor(ink)
    c.rect(16, top-header, 463, header, fill=1, stroke=0)
    headers = ['C38 guard', 'C39 guard', 'Main class', 'Off class', 'Evaluation scope']
    for i, value in enumerate(headers):
        text(xs[i]+7, top-12, value, 8.3, True, white)
    for index, row in enumerate(data['matrix']):
        y = top-header-rowh*(index+1)
        c.setFillColor(HexColor('#edf2f3') if index in (0, 3) else white)
        c.rect(16, y, 463, rowh, fill=1, stroke=0)
        values = ['on' if row['keep_C38'] else 'off', 'on' if row['keep_C39'] else 'off',
            'IN' if row['recorded_main_class_in_history_support'] else 'OUT',
            'IN' if row['recorded_off_class_in_history_support'] else 'OUT',
            ['Recorded main guard policy', 'Membership only; no replay',
             'Membership only; no replay', 'Recorded off guard policy'][index]]
        for col, value in enumerate(values):
            color = (teal if value == 'IN' else rust) if col in (2, 3) else ink
            text(xs[col]+7, y+5, value, 8.4, col in (2, 3), color)
        c.setStrokeColor(edge)
        c.setLineWidth(0.3)
        c.line(16, y, 479, y)
    text(16, 51, 'IN / OUT concerns historical-support membership only, not rerun posterior or output values.', 7.7)
    text(16, 39, 'Track counts do not establish FP/FN, identity accuracy or a quality improvement.', 7.7)
    text(16, 21, 'Source: committed events0-5 and independent recursive-SQL integer-path readback. No GT matching.', 7.0, color=muted)
    c.showPage()
    c.save()
    caption = r'''\caption{A fixed delayed-output observation in SPD train sequence0002, seed3407.
At event3, the main and recovery-off runs select different C39 history classes,
yet all 28 emitted predictions are byte-identical. At event4, C38 and C39 merge
into C40: the main run emits 34 predictions and recovery-off emits 38, with two
common track payloads differing in mean, covariance and score. Stored integer
root paths, original hashes and committed event bytes were independently checked
using recursive SQL. Each event4 class preserves its own event3 C39 projection;
the main run also changes its selected C38 history. Panel B evaluates only the
historical-support membership of these two recorded classes. Either original
off-history clause excludes the recorded main class; singly removing one clause
does not admit it. These cells are not counterfactual replay or posterior results.
Cumulative factor commitments match over events0--5 and no old-row rescore is
logged. This observational, failure-prefix comparison does not identify an
isolated C39 causal effect, evaluate GT quality or establish a same-resource
advantage or complete F/H acceptance.}
\label{fig:fixed0002-delayed-output-guards}
'''
    (HERE/'figure-caption.tex').write_text(caption)
    print(json.dumps(dict(PDF=str(path), bytes=path.stat().st_size, sha256=sha(path),
        vector_figure=True, source_data_SHA=sha(HERE/'figure-source-data.json'),
        new_model_or_numeric_experiment=False)))


if __name__ == '__main__':
    main()
