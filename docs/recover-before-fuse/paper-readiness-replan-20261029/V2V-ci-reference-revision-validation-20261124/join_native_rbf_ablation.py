"""Join independently accepted RBF variants against their matched bound replay."""
from statistics import mean, stdev
import json

from collect_pair_trackeval import PROTOCOL, pooled_summary
from join_native_m1_metrics import DELAYS, FIELDS, OUT, ROOT, SEEDS, verify_metrics
from package_native_identity_baselines import FILES as SCORING_FILES, MODEL as MODEL_PATH
from prepare_native_rbf_ablation_inputs import AUDIT, METHODS, PRIORITY_METHOD, variants
from read_native_metric_receipt import digest

CONTROL = METHODS[0]
OUTPUT = ROOT/'native-rbf-matched-ablation.json'
LABELS = {'rbf-no-history': '关闭历史特征', 'recovery-off-bound': '关闭跨事件恢复'}
RESTRICTED_CONTROL = 'recovery-off-bound'
RESTRICTED_OUTPUT = ROOT/'native-restricted-priority-comparison.json'


def ground_truth_pin(conversion):
    proof = conversion['fixed_official_ground_truth']
    assert proof['kind']=='fixed_official_gt_readback_v1'
    assert proof['frames']==1993 and proof['objects']==31419
    assert proof['official_sha256']==conversion['ground_truth_sha256']
    return proof['official_sha256']


def restricted_pair(group, paths, auxiliary, fit_path, input_sha):
    seed, delay = SEEDS[group//3], DELAYS[group%3]
    matched = []
    evidence = {}
    fit = json.loads(fit_path.read_bytes())
    assert fit['group'] == group and fit['native']['seed'] == seed and fit['native']['delay_us'] == delay*1000
    assert fit['weight_readback_verified'] is True
    for method in (RESTRICTED_CONTROL, PRIORITY_METHOD):
        folder = paths[method,group]
        replay_path, conversion_path, metrics_path = (folder/f'independent-{kind}.json'
            for kind in ('replay','conversion','metrics'))
        aux_path = auxiliary[method][group]
        replay, conversion, metrics, aux = (json.loads(path.read_bytes())
            for path in (replay_path,conversion_path,metrics_path,aux_path))
        assert replay['cohort'] == conversion['group'] == metrics['group'] == aux['group'] == group
        assert replay['events'] == conversion['frames'] == metrics['frames'] == aux['frames'] == 1993
        assert replay['sequences'] == conversion['sequences'] == metrics['sequences'] == 9
        assert replay['method'] == aux['method'] == method and aux['protocol'] == PROTOCOL
        assert replay['identity_input_audit_sha256'] == input_sha
        assert conversion['replay_archive_sha256'] == replay['artifact_sha256']
        assert metrics['conversion_sha256'] == digest(conversion_path)
        assert aux['formal_receipt_sha256'] == digest(metrics_path)
        assert aux['native_archive_sha256'] == metrics['archive_sha256']
        if method == PRIORITY_METHOD:
            assert replay['allocation'] == 'learned' and replay['priority_ledger_commit_streams_verified'] is True
            trajectories = replay['priority_search_trajectories']
            assert len(trajectories) == 9 and sum(r['events'] for r in trajectories.values()) == 1993
            assert sum(r['candidate_feature_rows'] for r in trajectories.values()) == replay['priority_score_rows_recomputed']
            assert replay['priority_fit_readback_sha256'] == digest(fit_path)
            assert replay['priority_checkpoint_sha256'] == fit['checkpoint_sha256']
            assert replay['priority_weights_sha256'] == fit['weights_sha256']
            assert replay['priority_training_manifest_sha256'] == fit['input_sha256']
            assert replay['priority_policy_signature'] == fit['policy_signature']
            assert replay['ci_source_sha256'] == fit['native']['ci_source_sha256']
        else:
            assert replay['allocation'] == 'bound'
        keys = ('native_cache_sha256','replay_events_sha256','paired_configuration_sha256',
                'checkpoint_sha256','model_sha256','scorer_signature','ci_source_sha256')
        common = {k:replay[k] for k in keys}
        common.update(ground_truth_sha256=ground_truth_pin(conversion), scoring_sources={
            MODEL_PATH+name:replay['source_sha256'][MODEL_PATH+name] for name in SCORING_FILES})
        matched.append(common)
        evidence[method] = dict(metrics=verify_metrics(metrics,seed,delay),replay_sha256=digest(replay_path),
            conversion_sha256=digest(conversion_path),official_metrics_sha256=digest(metrics_path),auxiliary_sha256=digest(aux_path))
    assert matched[0] == matched[1], 'restricted priority comparison changed a matched replay input'
    base, learned = (evidence[m]['metrics'] for m in (RESTRICTED_CONTROL, PRIORITY_METHOD))
    return dict(group=group, seed=seed, delay_ms=delay, matched_inputs=matched[0],
        fit_readback_sha256=digest(fit_path), receipts=evidence,
        effects={k:learned[k]-base[k] for k in FIELDS})


def join_restricted_priority_if_ready():
    from dispatch_native_restricted_priority import OUTPUT as FIT_ROOT

    methods = (RESTRICTED_CONTROL, PRIORITY_METHOD)
    paths = {(m,g):OUT/m/f'cohort{g}' for m in methods for g in range(9)}
    aux = {m:{g:ROOT/f'{m}-trackeval-readbacks'/f'trackeval-{g}.json' for g in range(9)} for m in methods}
    fits = {g:FIT_ROOT/f'cohort{g}-priority-fit-readback.json' for g in range(9)}
    required = [p/f'independent-{kind}.json' for p in paths.values() for kind in ('replay','conversion','metrics')]
    required.extend(p for by_group in aux.values() for p in by_group.values())
    required.extend(fits.values())
    audit = ROOT/AUDIT
    required.append(audit)
    if any(not path.exists() for path in required):
        return None
    dependencies = {str(path):digest(path) for path in required}
    if RESTRICTED_OUTPUT.exists():
        previous = json.loads(RESTRICTED_OUTPUT.read_bytes())
        artifact = ROOT/previous['auxiliary']['file']
        if previous['source_receipts'] == dependencies and artifact.exists() and digest(artifact) == previous['auxiliary']['sha256']:
            return RESTRICTED_OUTPUT
    records = [restricted_pair(g,paths,aux,fits[g],dependencies[str(audit)]) for g in range(9)]
    summary = {}
    for delay in DELAYS:
        effects = [r['effects'] for r in records if r['delay_ms']==delay]
        summary[delay] = {k:dict(mean=mean(r[k] for r in effects),sample_sd=stdev(r[k] for r in effects)) for k in FIELDS}
    bootstrap = pooled_summary(PRIORITY_METHOD,aux[PRIORITY_METHOD],aux[RESTRICTED_CONTROL],
                               reference_method=RESTRICTED_CONTROL)
    lines = ['# V2V 受限优先级消融', '',
        '每组覆盖九条官方 test 序列和 1,993 帧。每档按种子计算受限 learned 减受限 bound 的原生指标差值。', '',
        '| 延迟（ms） | AMOTA | AMOTP | sAMOTA |',
        '|---:|---:|---:|---:|']
    for delay, values in summary.items():
        cells = ' | '.join(f'{values[k]["mean"]:+.8f} ± {values[k]["sample_sd"]:.8f}' for k in FIELDS)
        lines.append(f'| {delay} | {cells} |')
    lines.extend(('',f'[辅助指标的九序列配对重采样]({bootstrap.name})',''))
    result = dict(method=PRIORITY_METHOD,reference=RESTRICTED_CONTROL,records=records,native_effects=summary,
        auxiliary=dict(file=bootstrap.name,sha256=digest(bootstrap)), source_receipts=dependencies)
    pending = RESTRICTED_OUTPUT.with_suffix('.partial')
    pending.write_text(json.dumps(result,indent=2)+'\n')
    RESTRICTED_OUTPUT.with_suffix('.md').write_text('\n'.join(lines))
    pending.replace(RESTRICTED_OUTPUT)
    print(RESTRICTED_OUTPUT,flush=True)
    return RESTRICTED_OUTPUT


def join_if_ready():
    if OUTPUT.exists():
        return OUTPUT
    paths = {(method, group): OUT/method/f'cohort{group}' for method in METHODS for group in range(9)}
    auxiliary = {method:{g:ROOT/f'{method}-trackeval-readbacks'/f'trackeval-{g}.json'
                         for g in range(9)} for method in METHODS}
    names = ('independent-replay.json', 'independent-conversion.json', 'independent-metrics.json')
    if any(not (folder/name).exists() for folder in paths.values() for name in names):
        return
    if any(not path.exists() for rows in auxiliary.values() for path in rows.values()):
        return
    prior_aux = {method:ROOT/f'{method}-trackeval-pooled-bootstrap.json' for method in METHODS}
    if any(not path.exists() for path in prior_aux.values()):
        return
    for method, path in prior_aux.items():
        report = json.loads(path.read_bytes())
        assert report['method']==method and report['protocol']==PROTOCOL and report['draws']==10000
        assert report['method_receipts']=={str(g):digest(r) for g,r in auxiliary[method].items()}

    audit = ROOT/AUDIT
    input_receipt = json.loads(audit.read_bytes())
    input_sha = digest(audit)
    records = []
    for group in range(9):
        seed, delay = SEEDS[group//3], DELAYS[group%3]
        inputs = input_receipt['groups'][f'{seed}/{delay*1000}']
        configurations = inputs['configurations']
        assert configurations == variants(configurations[CONTROL])
        record = dict(group=group, seed=seed, delay_ms=delay, methods={})
        common = {}
        control_scorer = None
        for method in METHODS:
            folder = paths[method,group]
            replay_path, conversion_path, metrics_path = (folder/name for name in names)
            replay, conversion, metrics = (json.loads(path.read_bytes())
                                            for path in (replay_path, conversion_path, metrics_path))
            report_path = auxiliary[method][group]
            report = json.loads(report_path.read_bytes())
            assert replay['cohort']==conversion['group']==metrics['group']==report['group']==group
            assert replay['events']==conversion['frames']==metrics['frames']==report['frames']==1993
            assert replay['sequences']==conversion['sequences']==metrics['sequences']==9
            assert report['method']==replay['method']==method and report['protocol']==PROTOCOL
            assert replay['artifact_sha256']==conversion['replay_archive_sha256']
            assert replay['identity_input_audit_sha256']==input_sha
            assert replay['checkpoint_sha256']==inputs['checkpoint_sha256']
            assert replay['history_features'] is configurations[method]['history_features']
            assert metrics['conversion_sha256']==digest(conversion_path)
            assert report['formal_receipt_sha256']==digest(metrics_path)
            assert report['native_archive_sha256']==metrics['archive_sha256']
            fixed = dict(gt=ground_truth_pin(conversion),model=replay['model_sha256'],
                         ci=replay['ci_source_sha256'],runner=replay['runner_sha256'],
                         scoring_sources=replay['source_sha256'])
            if not common:
                common = fixed
            else:
                assert common == fixed
            if method == CONTROL:
                control_scorer = replay['scorer_signature']
            elif method == 'rbf-no-history':
                assert replay['scorer_signature'] != control_scorer
            else:
                assert replay['scorer_signature'] == control_scorer
            record['methods'][method] = dict(metrics=verify_metrics(metrics,seed,delay),
                replay_sha256=digest(replay_path),conversion_sha256=digest(conversion_path),
                official_metrics_sha256=digest(metrics_path),auxiliary_sha256=digest(report_path))
        records.append(record)

    effects, auxiliary_pins = {}, {}
    for method in LABELS:
        table = {}
        for delay in DELAYS:
            pairs = [record['methods'] for record in records if record['delay_ms']==delay]
            table[delay] = {}
            for key in FIELDS:
                values = [pair[method]['metrics'][key]-pair[CONTROL]['metrics'][key] for pair in pairs]
                table[delay][key] = dict(mean=mean(values),sample_sd=stdev(values))
        effects[method] = table
        receipt = pooled_summary(method,auxiliary[method],auxiliary[CONTROL],reference_method=CONTROL)
        auxiliary_pins[method] = dict(file=receipt.name,sha256=digest(receipt))

    lines = ['# V2V RBF 恢复与历史特征消融', '',
        '每组覆盖九条官方 test 序列、1,993 帧。每档三种子均与同一轮 bound 运行配对。'
        '原生指标列为消融减对照，报告配对差值的均值与样本标准差。', '',
        '| 设置 | 延迟（ms） | AMOTA | AMOTP | sAMOTA |', '|---|---:|---:|---:|---:|']
    for method, table in effects.items():
        for delay, values in table.items():
            cells = ' | '.join(f'{values[k]["mean"]:+.8f} ± {values[k]["sample_sd"]:.8f}' for k in FIELDS)
            lines.append(f'| {LABELS[method]} | {delay} | {cells} |')
    lines.extend(['', '辅助跟踪指标按序列配对重采样 10,000 次，保留每条序列的三个种子。', ''])
    for method, pin in auxiliary_pins.items():
        lines.append(f'- [{LABELS[method]}的配对统计]({pin["file"]})')
    output = dict(control=CONTROL, input_sha256=input_sha, records=records,
                  independent_auxiliary_sources={method:digest(path) for method,path in prior_aux.items()},
                  native_paired_differences=effects, auxiliary_bootstrap=auxiliary_pins)
    pending = OUTPUT.with_suffix('.partial')
    pending.write_text(json.dumps(output,indent=2)+'\n')
    OUTPUT.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    pending.replace(OUTPUT)
    print(OUTPUT,flush=True)
    return OUTPUT


if __name__ == '__main__':
    print(join_if_ready() or 'waiting for the bound control and both accepted ablations',flush=True)
