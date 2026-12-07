"""Copy already qualified output/GT evidence into a new manuscript version.

No evaluator, model, state oracle or search is called by this documentation step.
"""
from pathlib import Path
import datetime
import hashlib
import json
import shutil

P = Path(__file__).resolve().parent
OLD = P / 'manuscript-calibration-integration-20261031T122439'
STATE = P / 'F0080-selected9D-input-preparation-20261031T115018'
GT = P / 'F0080-fixed-output-GT-geometry-preparation-20261031'


def ref(p):
    p = Path(p).resolve()
    b = p.read_bytes()
    return dict(path=str(p), bytes=len(b), sha256=hashlib.sha256(b).hexdigest())


def read_pin(pin):
    assert ref(pin['path']) == pin, pin
    return json.loads(Path(pin['path']).read_bytes())


def write(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2) + '\n')


def main():
    source_pins = {
        'selected9D': dict(path=str(STATE / 'complete-selected-state-pair-readback.json'), bytes=4262,
                           sha256='f4464c8a18c15eacdabda515dd2ac60fae45f1b6f13644bc400d9426da70310b'),
        'GT': dict(path=str(GT / 'complete-GT-geometry-readback.json'), bytes=5287,
                   sha256='8cce0ce31fd47e0e5f7bf224c09e3be98be696645fd132523a3f995ab8af2ced'),
    }
    receipts = {key: read_pin(pin) for key, pin in source_pins.items()}
    state, gt = receipts['selected9D'], receipts['GT']
    files = {}
    for group, receipt in receipts.items():
        files[group] = dict(receipt=source_pins[group])
        files[group].update(receipt['all6_output_files_full_SHA'])
        files[group].update({key: receipt[key] for key in ('contract', 'authorization', 'collector')})
        contract = read_pin(receipt['contract'])
        files[group].update({'code-' + key: pin for key, pin in contract.get('code', {}).items()})
        if 'inputs' in contract:
            files[group]['input-manifest'] = contract['inputs']
        for pin in files[group].values():
            assert ref(pin['path']) == pin
    assert state['baseline_original_all7_outputs_within1e8']
    cmp = state['comparison']
    assert cmp['got_count'] == cmp['reference_count'] == 24
    assert not cmp['missing'] and not cmp['added']
    assert len(cmp['changed_common_above_original_tolerance']) == 1
    changed = cmp['changed_common_above_original_tolerance'][0]
    assert not changed['class_changed']
    assert changed['errors']['mean'] > 1e-8
    assert changed['errors']['covariance'] < 1e-8 and changed['errors']['score'] == 0
    assert gt['baseline_summary'] == gt['control_summary']
    assert gt['baseline_match_count'] == gt['control_match_count'] == 1
    assert gt['same_match_identity_pairs'] and gt['original_legacy_baseline_1e8_reproduced']
    assert gt['independent_transform_and_exact_assignment_checks']
    roi = gt['changed_output_tracks_ROI'][changed['track_id']]
    assert all(not side['in_legacy_car50m_ROI'] and side['ego_XY_distance_m'] > 50 for side in roi.values())
    assert not gt['native_metrics_velocity_truth_or_identity_recovery_gain']
    parity = read_pin(state['all6_output_files_full_SHA']['baseline-original-output-parity.json'])
    assert parity['ATOL'] == parity['RTOL'] == 1e-8 and parity['all_original_event10_predictions_passed']
    values = {
        'component_count': 7, 'causal_observations': 261,
        'all_outputs_each_side': 24, 'changed_output_mean_count': 1,
        'baseline_max_abs_original_output_error': parity['result']['max_abs_error'],
        'max_mean_difference': changed['errors']['mean'],
        'max_covariance_difference': changed['errors']['covariance'],
        'max_score_difference': changed['errors']['score'],
        'changed_track_id': changed['track_id'],
        'baseline_changed_output_ego_XY_m': roi['baseline']['ego_XY_distance_m'],
        'control_changed_output_ego_XY_m': roi['control']['ego_XY_distance_m'],
        'ROI_predictions_each_side': gt['baseline_summary']['ROI_prediction_count'],
        'ROI_GT_each_side': gt['baseline_summary']['ROI_GT_count'],
        'matches_each_side': gt['baseline_match_count'],
        'unmatched_predictions_each_side': len(gt['baseline_summary']['unmatched_predictions']),
        'unmatched_GT_each_side': len(gt['baseline_summary']['unmatched_GT']),
        'matched_XY_distance_sum_each_side_m': gt['baseline_summary']['distance_sum_m'],
        'same_identity_pairs': gt['same_match_identity_pairs'],
        'semantic_ATOL': 1e-8, 'semantic_RTOL': 1e-8,
        'ROI_strict_less_m': 50, 'matching_strict_XY_less_m': 2,
        'native_tracking_quality_gain_proven': False,
        'full_F_H_I_K_A_K_accepted': False,
    }
    D = P / ('manuscript-output-GT-integration-' + datetime.datetime.now().strftime('%Y%m%dT%H%M%S'))
    D.mkdir()
    shutil.copy2(__file__, D / Path(__file__).name)
    shutil.copytree(OLD / 'review', D / 'review')
    dest = D / 'review/evidence/recovery-provenance/case0080/fixed-output-and-GT'
    dest.mkdir()
    mapping = []
    for group, group_files in files.items():
        out = dest / group
        out.mkdir()
        for key, pin in group_files.items():
            filename = key + Path(pin['path']).suffix
            target = out / filename
            shutil.copy2(pin['path'], target)
            assert ref(target)['sha256'] == pin['sha256']
            mapping.append(dict(role=group + '/' + key, original=pin,
                                review_relative=str(target.relative_to(D / 'review'))))
    write(dest / 'portable-source-map.json', dict(files=mapping, external_raw_inputs_pinned_not_duplicated=True))
    write(dest / 'full-precision-table.json', values)
    fragment = r'''
\clearpage
\section{Fixed-Output Follow-up: a Changed State without an In-ROI Geometric Gain}
\label{sec:0080-fixed-output-GT}
\noindent\textbf{Scope and sequence.} This follow-up concerns the same SPD training sequence 0080, seed 1337, event 10 search-activation control described above. It extends the earlier search-only evidence with two separately executed and independently read-back checks: selected 9D output recomputation, followed by a fixed-output cooperative-GT geometry diagnostic. It does not extend the control to an online recovery-disabled replay. The original source, seven components, 261 causal observations, frozen state functions and ATOL=RTOL=$10^{-8}$ are preserved. Search and model inference were not repeated for these checks; the existing factor qualification at $10^{-4}$ is inherited, not newly recomputed.

\noindent\textbf{Output check.} The frozen state oracle first reproduces all 24 original baseline outputs within the original tolerance; the largest absolute discrepancy is $2.573525\times10^{-12}$. Recomputing the control's already selected roots also produces 24 outputs with the same track identifiers and classes. One output mean changes above tolerance; covariance and score remain within tolerance. The maximum mean-component change is $0.007294735286$, while the maximum covariance discrepancy is $8.319456\times10^{-12}$ and the score discrepancy is zero. These are numerical differences, not errors against a velocity or identity ground truth. The selected-root change therefore has a demonstrable current-output effect, but this alone does not establish a quality improvement.

\noindent\textbf{Post-hoc geometry protocol.} Both frozen output sets are evaluated using the original cooperative-GT mapping (Car, Truck, Van and Bus), strict ego XY radius below 50\,m and strict XY matching distance below 2\,m. The original baseline result is reproduced before evaluating the control. Independent transform and exact-assignment checks accompany the preserved source implementation. This is the existing single-event geometry diagnostic, not the official native tracking evaluator. GT is not used by the search, state oracle, model, or priority selection.

\begin{center}
\setlength{\tabcolsep}{10pt}\renewcommand{\arraystretch}{1.15}
\begin{tabular}{lrr}
\toprule
Fixed-output diagnostic & Baseline & Search-activation control\\
\midrule
All emitted outputs & 24 & 24\\
Predictions inside original ROI & 8 & 8\\
GT objects inside original ROI & 3 & 3\\
Matched prediction--GT pairs & 1 & 1\\
Unmatched predictions & 7 & 7\\
Unmatched GT objects & 2 & 2\\
Matched XY distance sum (m) & 0.653587438135 & 0.653587438135\\
Changed output's ego XY radius (m) & 61.083964830346 & 61.083711386459\\
\bottomrule
\end{tabular}
\end{center}
\noindent\textbf{Table R1.} Both sides retain the same matched identity pair, unmatched prediction identifiers and unmatched GT identifiers. The only above-tolerance changed output lies outside the original ROI on both sides. ROI membership is frozen at the original threshold; it is not expanded to include this case. Full-precision values and both output/GT reports accompany the table in the evidence package.

\noindent\textbf{Result and limits.} There is no measured in-ROI geometric gain in this case. This unchanged result is retained alongside the verified legal-action and current-output differences. It neither proves nor disproves a full-sequence temporal identity benefit. It does not establish velocity truth, HOTA/AssA/IDF1/AMOTA improvement, a same-resource advantage, a posterior-quality certificate, or completion of the F/H/I/K or full A--K requirements. Formal tracking metrics and the complete matched-resource intervention remain separate missing evidence.

\noindent\textbf{Reproducibility.} The review package includes both six-file output collections, their complete SHA receipts, execution contracts, original approval records and frozen entry/collector sources. The original raw archive and larger input assets remain separately SHA-bound. This manuscript update reads the completed reports only; it executes no search, state, matching, model or experiment and does not modify any active task.
'''
    (D / 'fixed-output-GT-fragment.tex').write_text(fragment)
    tex = D / 'review/latex/supplement.tex'
    previous = tex.read_text()
    assert previous.count(r'\end{document}') == 1
    tex.write_text(previous.replace(r'\end{document}', fragment + '\n' + r'\end{document}'))
    assert all(ref(OLD / 'review' / f)['sha256'] == ref(D / 'review' / f)['sha256']
               for f in ['latex/main.tex', 'latex/main.pdf', 'pdf/main.pdf'])
    write(D / 'manuscript-source-binding.json', dict(
        kind='F0080_completed_fixed_output_and_GT_manuscript_binding_v1',
        at=datetime.datetime.now().astimezone().isoformat(), previous_supplement=ref(OLD / 'review/latex/supplement.tex'),
        previous_PDF=ref(OLD / 'review/pdf/supplement.pdf'), current_source=ref(tex),
        fragment=ref(D / 'fixed-output-GT-fragment.tex'), source_receipts=source_pins,
        source_map=ref(dest / 'portable-source-map.json'), table=ref(dest / 'full-precision-table.json'),
        old_source_prefix_exact=True, main_source_and_PDF_unchanged=True, old_versions_retained=True,
        no_new_numeric_execution=True, no_task_changes=True, no_external_publication=True,
        full_A_K_complete=False))
    (P / 'current-output-GT-manuscript-path.txt').write_text(str(D) + '\n')
    print(json.dumps(dict(directory=str(D), source=ref(tex), copied_source_files=len(mapping))))


if __name__ == '__main__':
    main()
