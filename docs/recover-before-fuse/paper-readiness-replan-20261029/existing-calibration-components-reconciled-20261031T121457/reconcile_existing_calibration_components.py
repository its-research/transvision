"""Read existing calibration evidence; never execute the original numerical audits."""
from pathlib import Path
import datetime
import hashlib
import json
import shutil

P = Path(__file__).resolve().parent
B = Path('/Volumes/Data/test/recover-before-fuse')


def ref(path, expected=None, size=None):
    path = Path(path).resolve()
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    after = path.stat()
    assert (before.st_ino, before.st_size, before.st_mtime_ns) == (after.st_ino, after.st_size, after.st_mtime_ns), path
    digest = h.hexdigest()
    assert expected is None or digest == expected, path
    assert size is None or before.st_size == size, path
    return dict(path=str(path), bytes=before.st_size, sha256=digest)


def load(path):
    return json.loads(Path(path).read_bytes())


def plan_receipts(value):
    if isinstance(value, dict):
        if set(('p', 'h')) <= value.keys():
            yield ref(value['p'], value['h'])
        else:
            for child in value.values():
                yield from plan_receipts(child)
    elif isinstance(value, list):
        for child in value:
            yield from plan_receipts(child)


def main():
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    out = P / ('existing-calibration-components-reconciled-' + now.strftime('%Y%m%dT%H%M%S'))
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    registry_path = P / 'BC-six-model-reuse-and-claim-boundaries-20261031/current-six-model-registry-and-limits.json'
    registry = load(registry_path)
    registry_pin = ref(registry_path)
    old = P / 'calibration-existing-evidence-scope-20261030/existing-calibration-scope-readback.json'
    inventory = P / 'calibration-heldout-platform-inventory-20261031T120618/three-fit-task-current-metadata.json'
    datasets = []
    table = []
    for dataset, stem, report_name, audit_stem, audit_name in [
        ('spd', 'rbf-SPD-full-frozen-train-calibration-diagnostics-20261007T131148921445Z',
         'independent-calibration-diagnostics.json',
         'rbf-SPD-frozen-calibration-independent-statistical-audit-20261007T131417868391Z',
         'independent-complete-statistical-audit.json'),
        ('v2v4real', 'rbf-V2V-frozen-train-full-test-calibration-relative-pose-v2-20261007T124241866822Z',
         'independent-calibration-analysis.json',
         'rbf-V2V-calibration-independent-statistical-audit-20261007T124425573654Z',
         'independent-bootstrap-and-partition-audit.json')]:
        root = B / 'artifacts' / stem
        source = B / 'source-freezes' / stem
        stat_source = B / 'source-freezes' / audit_stem
        report = load(root / report_name)
        stat = load(root / audit_name)
        plan = load(source / 'plan.json')
        stat_plan = load(stat_source / 'plan.json')
        pins = [ref(source / 'analysis.py', report['source_sha256']),
                ref(source / 'plan.json', report['plan_sha256']),
                ref(stat_source / 'audit.py', stat['source_sha256']),
                ref(stat_source / 'plan.json', stat['plan_sha256']),
                ref(root / report_name, stat.get('original_analysis_sha256', stat.get('analysis_sha256'))),
                ref(root / audit_name)]
        assert stat_plan['source_sha256'] == stat['source_sha256']
        assert plan['source_sha256'] == report['source_sha256']
        pins.extend(plan_receipts(plan))
        pins.extend(ref(path, digest) for path, digest in stat_plan.get('pins', {}).items())
        if dataset == 'v2v4real':
            manifest_path = B / 'source-freezes/rbf-qualified-V2V-full-test-calibration-stat-audit-evidence-20261007T124557273739Z/manifest.json'
            manifest = load(manifest_path)
            assert len(manifest['members']) == 18
            pins.append(ref(manifest_path))
            pins.extend(ref(x['path'], x['sha256'], x['bytes']) for x in manifest['members'])
        # Rehash the exact small cache manifests and calibration parameters also
        # registered in the original analysis. Do not rescan the raw corpus.
        joins = []
        for spec in plan['seeds']:
            seed = spec['seed']
            model = next(x for x in registry['current_models'] if x['dataset'] == dataset and x['seed'] == seed)
            c = spec['calibration']; m = spec['cache_manifest']
            assert report['input_sha256'][c['p']] == c['h'] == model['frozen_cache_identity']['calibration_sha256']
            assert report['input_sha256'][m['p']] == m['h']
            calibration_pin = ref(c['p'], c['h'])
            manifest_pin = ref(m['p'], m['h'])
            cache = load(m['p'])
            assert cache['gt_in_cache'] is False
            if dataset == 'spd':
                assert cache['calibration_sha256'] == c['h']
                assert cache['split'] == 'val' and cache['frame_count'] == 7189
            else:
                assert cache['split'] == 'official_test' and cache['frame_count'] == 3986
                assert set(model['frozen_cache_identity']['detector_checkpoint_sha256'].values()) == {cache['producer']['detector_checkpoint_sha256']}
                assert cache['producer']['feature_method'] == model['frozen_cache_identity']['feature_method'] if 'feature_method' in cache['producer'] else True
                receipt = ref(spec['calibration_receipt']['p'], spec['calibration_receipt']['h'])
                assert cache['producer']['calibration_receipt_sha256'] == receipt['sha256']
            joins.append(dict(seed=seed, calibration=calibration_pin, cache_manifest=manifest_pin,
                              current_registry_calibration_identical=True,
                              original_input_admission=ref(spec['cache_proof']['p'], spec['cache_proof']['h']),
                              identity_posterior_calibration_proven=False))
        assert {x['seed'] for x in report['results']} == {1337, 2027, 3407}
        assert report['bootstrap_seed'] == stat['bootstrap_seed'] == 1337
        assert report['bootstrap_repeats'] == stat['bootstrap_repeats'] == 10000
        assert report['bin_count'] == 10
        assert not report['full_K_qualified'] and not stat['full_K_qualified']
        assert not report['full_paper_qualified'] and not stat['full_paper_qualified']
        if dataset == 'spd':
            assert len(report['sequence_ids']) == 21 and len(report['statistics']) == len(stat['checks']) == 12
            assert all(report[k] for k in ('full_scalar_vector_candidate_selection_and_labels_agree', 'scalar_fsum_total_metrics_verified', 'independent_index_gather_and_weighted_bootstrap_sufficient_statistics_agree', 'train_calibration_parameters_unchanged', 'seen_val_exploratory_only'))
            assert not report['validation_used_for_refit_or_parameter_selection'] and not report['joint_identity_posterior_or_recovery_certificate']
            assert all(stat[k] for k in ('all_selected_events_partitioned_exactly_once', 'all_12_side_class_metric_scopes_reconstructed', 'all_scalar_frozen_parameter_probabilities_verified', 'all_three_seed_means_and_sample_standard_deviations_verified', 'all_cluster_confidence_intervals_verified'))
        else:
            assert len(report['sequence_ids']) == 9 and len(report['statistics']) == len(stat['checks']) == 3
            assert all(report[k] for k in ('matching_and_coordinate_scalar_vector_full_agreement', 'scalar_fsum_metric_check', 'train_parameters_unchanged', 'known_train_test_content_overlap'))
            assert not any(report[k] for k in ('test_used_for_fit_or_selection', 'independent_generalization_claim', 'joint_posterior_TV_or_recovery_certificate'))
            assert all(stat[k] for k in ('all_three_seed_events_partitioned_exactly_once', 'all_sequence_side_bin_sufficient_statistics_reconstructed', 'independent_multinomial_count_weighting_matches_index_gather'))
        for scope in report['statistics']:
            assert scope['metric_order'] == ['brier', 'nll', 'ece']
            mean = scope.get('raw_calibrated_seed_mean', scope.get('seed_mean'))
            std = scope.get('raw_calibrated_seed_sample_std', scope.get('seed_sample_std'))
            for j, metric in enumerate(scope['metric_order']):
                table.append(dict(dataset=dataset, side=scope.get('side', scope.get('scope')),
                                  class_scope=scope.get('class_scope', 'vehicle'), metric=metric,
                                  raw_seed_mean=mean[0][j], calibrated_seed_mean=mean[1][j],
                                  raw_seed_sample_std=std[0][j], calibrated_seed_sample_std=std[1][j],
                                  calibrated_minus_raw=scope['calibrated_minus_raw_mean'][j],
                                  paired_sequence_cluster_95pct_CI=scope['paired_sequence_cluster_95pct_CI'][j],
                                  values_copied_from_original_report=True))
        unique = {x['path']: x for x in pins}
        datasets.append(dict(dataset=dataset, checked_existing_files=list(unique.values()),
                             original_analysis=ref(root / report_name), independent_statistical_audit=ref(root / audit_name),
                             source_plans=[ref(source / 'plan.json'), ref(stat_source / 'plan.json')],
                             current_frontend_joins=joins, seed_coverage=report['results'],
                             sequence_ids=report['sequence_ids'], matching=report['matching'],
                             original_candidate_policy=report.get('original_candidate_policy', 'original frozen cache candidate domain'),
                             probability_bins=10, bootstrap_seed=1337, bootstrap_repeats=10000,
                             bootstrap_unit=report['bootstrap_unit'], metric_scopes=len(report['statistics']),
                             current_raw_GT_and_detector_corpus_rehashed=False,
                             original_raw_input_admission_inherited=True, binary_candidate_existence_component_reusable=True,
                             full_identity_posterior_calibration=False, full_K_accepted=False))
    assert len(table) == 45
    (out / 'existing-diagnostic-table.json').write_text(json.dumps(dict(kind='existing_calibration_diagnostic_values_copy_v1', rows=table), indent=2) + '\n')
    summary = dict(kind='existing_completed_binary_calibration_components_current_source_reconciliation_v1',
                   at=now.isoformat(), current_model_registry=registry_pin,
                   previous_fit_only_scope_index=ref(old), fit_task_metadata_inventory=ref(inventory),
                   datasets=datasets, table=ref(out / 'existing-diagnostic-table.json'),
                   existing_components_reused_without_recomputation=True,
                   all_six_current_frontend_calibration_parameters_SHA_match=True,
                   SPD_seen_val_exploratory_only=True, V2V_known_train_test_content_overlap=True,
                   V2V_rigid_pose_native_metric_gate_not_bypassed=True,
                   new_fit_or_model_or_matching_or_bootstrap_execution=False,
                   full_identity_posterior_or_true_risk_calibration_proven=False,
                   full_K_accepted=False, full_A_K_complete=False,
                   remaining='Complete all required methods/seeds/native metrics, joint-posterior/quality-bound premises and causal/cost evidence; preserve exploratory and overlap disclosures.',
                   auditor=ref(__file__))
    (out / 'complete-component-readback.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    lines = ['# 已有候选存在概率校准证据', '',
             '本表仅摘录已完成并独立审计的原报告；本轮完整SHA重绑定，不重新拟合或评价。',
             'SPD为已见val探索性评价；V2V官方test存在已知train/test内容重叠，不能宣称独立泛化。',
             '概率含义为冻结候选域内的二元存在概率，不代表联合身份后验、恢复质量证书或跟踪指标。', '',
             '| 数据集/范围 | 指标 | 原分数均值±样本标准差 | 校准后均值±样本标准差 | 校准−原值的95%配对序列CI |',
             '|---|---|---|---|---|']
    for row in table:
        lo, hi = row['paired_sequence_cluster_95pct_CI']
        lines.append(f"| {row['dataset']}/{row['side']}/{row['class_scope']} | {row['metric']} | {row['raw_seed_mean']:.6f} ± {row['raw_seed_sample_std']:.6f} | {row['calibrated_seed_mean']:.6f} ± {row['calibrated_seed_sample_std']:.6f} | [{lo:.6f}, {hi:.6f}] |")
    lines += ['', '三种子；10个固定分箱；固定种子1337、10,000次序列级配对cluster bootstrap。保留所有侧/类别范围及跨零区间，不声称全部分组均改善。',
              '原始GT/检测大语料沿用原独立输入准入；本轮未重新扫描大语料、运行原数值脚本或绕过V2V刚体姿态门槛。', '']
    (out / 'existing-calibration-evidence.md').write_text('\n'.join(lines))
    print(json.dumps(dict(output=str(out), receipt=ref(out / 'complete-component-readback.json'), scopes=15, metric_rows=45)))


if __name__ == '__main__':
    main()
