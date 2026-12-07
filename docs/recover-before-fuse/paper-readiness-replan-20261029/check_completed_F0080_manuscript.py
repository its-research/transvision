"""Read the rendered PDF, copied source reports and archive; no experiments."""
from pathlib import Path
import datetime
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
from pypdf import PdfReader

P = Path(__file__).resolve().parent
D = Path((P / 'current-output-GT-manuscript-path.txt').read_text().strip())
OLD = P / 'manuscript-calibration-integration-20261031T122439'
ROOT = D / 'review'
E = ROOT / 'evidence/recovery-provenance/case0080/fixed-output-and-GT'


def ref(path):
    path = Path(path).resolve()
    b = path.read_bytes()
    return dict(path=str(path), bytes=len(b), sha256=hashlib.sha256(b).hexdigest())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    shutil.copy2(__file__, D / Path(__file__).name)
    pdf = D / 'tmp/pdfs/supplement.pdf'
    doc = PdfReader(pdf)
    prior = PdfReader(OLD / 'review/pdf/supplement.pdf')
    assert len(doc.pages) == 12 and len(prior.pages) == 11
    assert all(doc.pages[i].extract_text() == prior.pages[i].extract_text() for i in range(11))
    binding = json.loads((D / 'manuscript-source-binding.json').read_bytes())
    old_tex = Path(binding['previous_supplement']['path']).read_text()
    assert (ROOT / 'latex/supplement.tex').read_text() == old_tex.replace(
        r'\end{document}', (D / 'fixed-output-GT-fragment.tex').read_text() + '\n' + r'\end{document}')
    source_map = json.loads((E / 'portable-source-map.json').read_bytes())['files']
    for row in source_map:
        actual = ref(ROOT / row['review_relative'])
        assert actual['bytes'] == row['original']['bytes'] and actual['sha256'] == row['original']['sha256']
        assert ref(row['original']['path']) == row['original']
    s = json.loads((E / 'selected9D/receipt.json').read_bytes())
    g = json.loads((E / 'GT/receipt.json').read_bytes())
    sc = json.loads((E / 'selected9D/contract.json').read_bytes())
    values = json.loads((E / 'full-precision-table.json').read_bytes())
    assert values['component_count'] == sc['components'] == 7
    assert values['causal_observations'] == sc['observations'] == 261
    assert sc['original_semantic_ATOL_RTOL'] == [1e-8, 1e-8]
    sid = values['changed_track_id']
    roi = g['changed_output_tracks_ROI'][sid]
    expected = [
        ('All emitted outputs', [str(s['comparison']['reference_count']), str(s['comparison']['got_count'])]),
        ('Predictions inside original ROI', [str(g[x]['ROI_prediction_count']) for x in ('baseline_summary', 'control_summary')]),
        ('GT objects inside original ROI', [str(g[x]['ROI_GT_count']) for x in ('baseline_summary', 'control_summary')]),
        ('Matched prediction–GT pairs', [str(g[x]) for x in ('baseline_match_count', 'control_match_count')]),
        ('Unmatched predictions', [str(len(g[x]['unmatched_predictions'])) for x in ('baseline_summary', 'control_summary')]),
        ('Unmatched GT objects', [str(len(g[x]['unmatched_GT'])) for x in ('baseline_summary', 'control_summary')]),
        ('Matched XY distance sum (m)', [f"{g[x]['distance_sum_m']:.12f}" for x in ('baseline_summary', 'control_summary')]),
        ('Changed output’s ego XY radius (m)', [f"{roi[x]['ego_XY_distance_m']:.12f}" for x in ('baseline', 'control')]),
    ]
    lines = doc.pages[11].extract_text().splitlines()
    checked = []
    for label, want in expected:
        matches = [line for line in lines if line.startswith(label + ' ')]
        assert len(matches) == 1, label
        actual = matches[0][len(label):].strip().split()
        assert actual == want, (label, actual, want)
        checked.append(dict(label=label, original_rounded_values=want, actual_PDF_values=actual))
    assert g['baseline_summary'] == g['control_summary'] and g['same_match_identity_pairs']
    assert all(not roi[x]['in_legacy_car50m_ROI'] for x in ('baseline', 'control'))
    text = '\n'.join(lines)
    assert 'There is no measured in-ROI geometric gain in this case.' in text
    assert 'not the official native tracking evaluator' in text
    assert 'It neither proves nor disproves a full-sequence temporal identity benefit.' in text
    log = (D / 'tmp/pdfs/supplement.log').read_text()
    assert not any(x in log for x in ['Overfull', 'undefined references', 'Label(s) may have changed'])
    for name in ['latex/main.tex', 'pdf/main.pdf']:
        assert ref(OLD / 'review' / name)['sha256'] == ref(ROOT / name)['sha256']
    output = D / 'output/pdf/recover-before-fuse-supplement-with-output-and-GT.pdf'
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pdf, output)
    shutil.copy2(pdf, ROOT / 'pdf/supplement.pdf')
    with (ROOT / 'README.md').open('a') as f:
        f.write('\n## Completed fixed-output follow-up, 2026-10-31\n\nSupplement page12 reports the separately qualified selected9D and fixed-output cooperative-GT checks of SPD train0080/event10. Original24 outputs pass1e-8; one control output mean changes, but both versions are outside the original strict50mROI. Both sides have8 ROI predictions,3 GT objects,1 identical match,7 unmatched predictions and2 unmatchedGT; matched distance is unchanged. This is a retained negative/unchanged local geometry diagnostic, not native tracking metrics or proof of identity/velocity quality. The first11 supplement pages and original main-paper files remain unchanged. Evidence copies, full-precision table and original source mappings are under evidence/recovery-provenance/case0080/fixed-output-and-GT. The manuscript operation performs no numerical experiment and publishes nothing externally.\n')
    qa = dict(
        kind='F0080_completed_output_GT_supplement_source_render_readback_v1',
        at=datetime.datetime.now().astimezone().isoformat(), PDF=ref(output),
        source_TeX=ref(ROOT / 'latex/supplement.tex'), source_binding=ref(D / 'manuscript-source-binding.json'),
        table=ref(E / 'full-precision-table.json'), source_map=ref(E / 'portable-source-map.json'),
        state_receipt=binding['source_receipts']['selected9D'], GT_receipt=binding['source_receipts']['GT'],
        checker=ref(D / Path(__file__).name), rendered_contact=ref(D / 'tmp/pdfs/contact.png'),
        rendered_page12=ref(D / 'tmp/pdfs/full-12.png'),
        pages=12, first11_pages_text_exactly_original=True, previous_source_exact_prefix=True,
        original_main_tex_and_PDF_byte_identical=True, old_versions_preserved=True,
        copied_source_files_all_complete_SHA_verified=len(source_map), actual_PDF_numeric_cells_checked=16,
        actual_PDF_table_rows=checked, all12_pages_rendered=True,
        contact_sheet_and_full_page12_visually_reviewed=True,
        no_clipping_overlap_or_missing_content_observed=True,
        no_overfull_or_undefined_references=True,
        unchanged_ROI_geometry_and_outside_ROI_changed_output_disclosed=True,
        geometry_not_native_metrics_or_identity_gain=True,
        new_numerical_execution=False, existing_tasks_changed=False, externally_published=False,
        full_F_H_I_K_A_K_accepted=False)
    write(D / 'complete-output-GT-supplement-readback.json', qa)
    shutil.copy2(D / 'complete-output-GT-supplement-readback.json', E / 'current-supplement-QA.json')
    shutil.copy2(ROOT / 'MANIFEST.json', ROOT / 'PREVIOUS_OUTPUT_GT_REVIEW_MANIFEST.json')
    manifest = {str(f.relative_to(ROOT)): {k: v for k, v in ref(f).items() if k != 'path'}
                for f in sorted(ROOT.rglob('*')) if f.is_file() and f.name != 'MANIFEST.json'}
    write(ROOT / 'MANIFEST.json', dict(kind='local_review_package_full_member_SHA_v1', files=manifest))
    r = subprocess.run([sys.executable, '-B', str(ROOT / 'verify_portable_scope.py')], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    scope = json.loads(r.stdout)
    archive = D / 'recover-before-fuse-review-with-output-and-GT.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for f in sorted(ROOT.rglob('*')):
            if f.is_file():
                tar.add(f, arcname=str(f.relative_to(ROOT)), recursive=False)
    with tarfile.open(archive, 'r:gz') as tar:
        members = tar.getmembers()
        assert all(m.isfile() for m in members)
        assert len({m.name for m in members}) == len(members) == len(manifest) + 1
        assert {m.name for m in members} == set(manifest) | {'MANIFEST.json'}
        for member in members:
            data = tar.extractfile(member).read()
            assert data == (ROOT / member.name).read_bytes(), member.name
            if member.name in manifest:
                assert len(data) == manifest[member.name]['bytes']
                assert hashlib.sha256(data).hexdigest() == manifest[member.name]['sha256']
    result = dict(kind='F0080_output_GT_review_full_archive_member_SHA_readback_v1',
                  at=datetime.datetime.now().astimezone().isoformat(), archive=ref(archive),
                  members=len(members), manifest=ref(ROOT / 'MANIFEST.json'),
                  supplement_QA=ref(D / 'complete-output-GT-supplement-readback.json'),
                  all_members_complete_bytes_equal=True, original_scope_checker=scope,
                  main_source_and_PDF_unchanged=True, new_numerical_execution=False,
                  externally_published=False, full_A_K_complete=False)
    write(D / 'complete-review-package-member-SHA-readback.json', result)
    print(json.dumps(dict(PDF=ref(output), QA=result['supplement_QA'], archive=result['archive'], members=len(members))))


if __name__ == '__main__':
    main()
