"""Validate the completed documentation artifact and its original evidence pins."""
from pathlib import Path
import hashlib
import json
import tarfile


def ref(path):
    path = Path(path)
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def read(pin):
    assert ref(pin['path']) == pin
    return json.loads(Path(pin['path']).read_bytes())


def validate(qa_pin, archive_pin):
    qa = read(qa_pin)
    assert qa['kind'] == 'F0080_completed_output_GT_supplement_source_render_readback_v1'
    assert qa['pages'] == 12 and qa['actual_PDF_numeric_cells_checked'] == 16
    for key in ('PDF', 'source_TeX', 'source_binding', 'table', 'source_map', 'state_receipt', 'GT_receipt',
                'checker', 'rendered_contact', 'rendered_page12'):
        pin = qa[key]
        assert ref(pin['path']) == pin
    for key in ('first11_pages_text_exactly_original', 'previous_source_exact_prefix',
                'original_main_tex_and_PDF_byte_identical', 'old_versions_preserved', 'all12_pages_rendered',
                'contact_sheet_and_full_page12_visually_reviewed', 'no_clipping_overlap_or_missing_content_observed',
                'no_overfull_or_undefined_references', 'unchanged_ROI_geometry_and_outside_ROI_changed_output_disclosed',
                'geometry_not_native_metrics_or_identity_gain'):
        assert qa[key] is True
    assert not any(qa[key] for key in ('new_numerical_execution', 'existing_tasks_changed', 'externally_published', 'full_F_H_I_K_A_K_accepted'))
    sources = read(qa['source_binding'])
    assert sources['source_receipts'] == {'selected9D': qa['state_receipt'], 'GT': qa['GT_receipt']}
    for group in ('state_receipt', 'GT_receipt'):
        receipt = read(qa[group])
        assert len(receipt['all6_output_files_full_SHA']) == 6
        for pin in receipt['all6_output_files_full_SHA'].values():
            assert ref(pin['path']) == pin
    gt = read(qa['GT_receipt'])
    table = read(qa['table'])
    assert gt['baseline_summary'] == gt['control_summary']
    assert gt['baseline_match_count'] == gt['control_match_count'] == table['matches_each_side'] == 1
    assert gt['same_match_identity_pairs'] and table['same_identity_pairs']
    assert table['ROI_predictions_each_side'] == 8 and table['ROI_GT_each_side'] == 3
    assert table['unmatched_predictions_each_side'] == 7 and table['unmatched_GT_each_side'] == 2
    assert table['matched_XY_distance_sum_each_side_m'] == gt['baseline_summary']['distance_sum_m']
    assert all(not x[side]['in_legacy_car50m_ROI'] for x in gt['changed_output_tracks_ROI'].values() for side in ('baseline', 'control'))
    assert not table['native_tracking_quality_gain_proven'] and not table['full_F_H_I_K_A_K_accepted']
    archive = read(archive_pin)
    assert archive['kind'] == 'F0080_output_GT_review_full_archive_member_SHA_readback_v1'
    assert archive['supplement_QA'] == qa_pin and archive['members'] == 130
    assert archive['all_members_complete_bytes_equal'] and archive['main_source_and_PDF_unchanged']
    assert not archive['new_numerical_execution'] and not archive['externally_published'] and not archive['full_A_K_complete']
    pin = archive['archive']; assert ref(pin['path']) == pin
    manifest = read(archive['manifest'])['files']
    root = Path(archive['manifest']['path']).parent
    mapping = read(qa['source_map'])['files']
    assert len(mapping) == qa['copied_source_files_all_complete_SHA_verified'] == 29
    for item in mapping:
        source = item['original']; assert ref(source['path']) == source
        copied = ref(root / item['review_relative'])
        assert (copied['bytes'], copied['sha256']) == (source['bytes'], source['sha256'])
    with tarfile.open(archive['archive']['path'], 'r:gz') as tar:
        members = tar.getmembers()
        assert len(members) == len({m.name for m in members}) == archive['members']
        assert {m.name for m in members} == set(manifest) | {'MANIFEST.json'}
        for member in members:
            assert member.isfile()
            data = tar.extractfile(member).read()
            assert data == (root / member.name).read_bytes()
            if member.name in manifest:
                p = manifest[member.name]
                assert len(data) == p['bytes'] and hashlib.sha256(data).hexdigest() == p['sha256']
    return dict(qa=qa_pin, archive=archive_pin, pages=12, same_ROI_geometry=True,
                numerical_execution=False, full_A_K_complete=False)
