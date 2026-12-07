"""Compare V2V pair-tracker interventions to their matching learned+CI control."""
import json
import hashlib
import math
from statistics import mean, stdev

from collect_pair_trackeval import FIELDS as AUX_FIELDS, PROTOCOL, pooled_summary
from collect_native_clearml import CoverageReader, metadata_for
from compare_native_m1_counts import decompose
from dispatch_native_m1_readback import worker_inputs
from join_native_m1_metrics import DELAYS, FIELDS, OUT, ROOT, SEEDS, verify_metrics
from join_native_rbf_ablation import ground_truth_pin
from read_native_metric_receipt import digest

CONTROL = 'learned-ci'
VARIANTS = {'m0':'诊断对照', 'm2':'匹配分量采用路端传播状态',
            'm3':'残余分数采用原校准值', 'm4':'仅新生使用原校准值'}
OUTPUT = ROOT/'native-pair-ablation-comparison.json'
KIND = 'v2v_native_pair_ablations_v1'
M4_MECHANISM = ROOT/'m4-native-pair-mechanism-comparison.json'
M4_BIRTH_READBACK = ROOT/'m4-native-birth-score-coverage.json'


def source_pins(method):
    native = ROOT/f'{method}-official-comparison.json'
    aux = ROOT/f'{method}-trackeval-pooled-bootstrap.json'
    if native.exists():
        counts = {g:OUT/method/f'cohort{g}'/'independent-operating-counts.json' for g in range(9)}
        pins = dict(native_sha256=digest(native),auxiliary_sha256=digest(aux) if aux.exists() else None,
                    operating_counts_sha256={str(g):digest(path) for g,path in counts.items() if path.exists()})
        if method == 'm4' and M4_MECHANISM.exists():
            pins.update(mechanism_sha256=digest(M4_MECHANISM),birth_readback_sha256=digest(M4_BIRTH_READBACK))
        return pins


def checked_count_sweep(method, group, record, source):
    path = OUT/method/f'cohort{group}'/'independent-operating-counts.json'
    assert digest(path) == source['operating_counts_sha256'][str(group)]
    data = json.loads(path.read_bytes())
    assert data['group'] == group and data['formal_receipt_sha256'] == record['receipt_sha256']['metrics']
    return data['sweep']


def matched_error_effects(method, baseline, peer, sources):
    if any(len(sources[name]['operating_counts_sha256']) != 9 for name in (CONTROL,method)):
        return None
    groups = {}
    for group in range(9):
        a, b = (checked_count_sweep(name,group,rows[group],sources[name])
                for name,rows in ((CONTROL,baseline),(method,peer)))
        effect = decompose(a,b,baseline[group]['metrics']['AMOTA'],peer[group]['metrics']['AMOTA'])
        groups[group] = dict(shared_targets=effect['shared_targets'], control_only_targets=effect['main_only_targets'],
            variant_only_targets=effect['m1_only_targets'], variant_minus_control_AMOTA=effect['m1_minus_main_AMOTA'],
            unmatched_target_contribution=effect['unmatched_target_contribution'], **effect['matched_target_contributions'])
    return dict(groups=groups, by_delay={delay:{key:mean(groups[g][key] for g in range(offset,9,3))
          for key in ('FP','FN','IDS','unmatched_target_contribution','variant_minus_control_AMOTA')}
          for offset,delay in enumerate(DELAYS)})


def opening_frame_hashes(path, expected_sha256):
    assert digest(path)==expected_sha256
    heads = {}
    with path.open('rb') as stream:
        for raw in stream:
            frame = json.loads(raw)
            sequence = frame['sequence_id']
            if sequence not in heads:
                heads[sequence] = dict(frame_index=frame['frame_index'], sha256=hashlib.sha256(raw).hexdigest())
    assert len(heads)==9
    return heads


def sequence_examples(control, variant):
    import numpy as np
    from tools.event_track_v2x.stage1_sequence_statistics import aggregate, metric_values, sufficient

    pairs = [(json.loads(control[group].read_bytes()), json.loads(variant[group].read_bytes()))
             for group in range(9)]
    for pair in pairs:
        for receipt in pair:
            sequences = sorted(receipt['per_sequence'])
            stats = sufficient(receipt['sufficient_by_sequence'], sequences)
            derived = metric_values(aggregate(stats, np.eye(len(sequences), dtype=np.int64)))
            recorded = [[receipt['per_sequence'][seq][k] for k in AUX_FIELDS] for seq in sequences]
            np.testing.assert_allclose(derived, recorded, rtol=0, atol=1e-12)
    output = {}
    for offset, delay in enumerate(DELAYS):
        by_seed = pairs[offset::3]
        rows = []
        for sequence, frame_count in sorted(by_seed[0][0]['input']['frames'].items()):
            per_seed = {}
            for seed, (baseline, peer) in zip(SEEDS, by_seed, strict=True):
                assert baseline['input']['frames'][sequence] == peer['input']['frames'][sequence] == frame_count
                key = f'gt/{sequence}.txt'
                assert baseline['input']['files'][key] == peer['input']['files'][key]
                per_seed[seed] = {k: peer['per_sequence'][sequence][k] - baseline['per_sequence'][sequence][k]
                                  for k in AUX_FIELDS}
            rows.append(dict(sequence=sequence, frames=frame_count, by_seed=per_seed,
                mean_delta={k: mean(metrics[k] for metrics in per_seed.values()) for k in AUX_FIELDS}))
        lowest = min(rows, key=lambda row: row['mean_delta']['HOTA'])
        highest = max(rows, key=lambda row: row['mean_delta']['HOTA'])
        output[delay] = dict(all_sequences=rows,
                             positive=highest['sequence'] if highest['mean_delta']['HOTA'] > 0 else None,
                             negative=lowest['sequence'] if lowest['mean_delta']['HOTA'] < 0 else None)
    return output


def read_method(method, pins, client):
    native = ROOT/f'{method}-official-comparison.json'
    prior = ROOT/f'{method}-trackeval-pooled-bootstrap.json'
    assert digest(native)==pins['native_sha256']
    official = json.loads(native.read_bytes())['records']
    pooled = None
    if pins['auxiliary_sha256']:
        assert digest(prior) == pins['auxiliary_sha256']
        pooled = json.loads(prior.read_bytes())
        assert pooled['method'].lower()==method and pooled['protocol']==PROTOCOL and pooled['draws']==10000
    assert len(official)==9
    records, auxiliary, producers = {}, {}, {}
    for group in range(9):
        seed,delay = SEEDS[group//3],DELAYS[group%3]
        ref = official[group]
        assert (ref['cohort'],ref['seed'],ref['delay_ms'])==(group,seed,delay)
        folder = OUT/method/f'cohort{group}'
        paths = {key:folder/f'independent-{key}.json' for key in ('replay','conversion','metrics')}
        files = {key:json.loads(path.read_bytes()) for key,path in paths.items()}
        replay, conversion, metrics = (files[key] for key in ('replay','conversion','metrics'))
        aux = ROOT/f'{method}-trackeval-readbacks'/f'trackeval-{group}.json'
        assert replay['method'].lower()==method
        assert replay['cohort']==conversion['group']==metrics['group']==group
        assert replay['events']==conversion['frames']==metrics['frames']==1993
        assert replay['sequences']==conversion['sequences']==metrics['sequences']==9
        assert replay['artifact_sha256']==conversion['replay_archive_sha256']
        assert replay['single_source_starts']==(9 if delay==200 else 0)
        assert metrics['conversion_sha256']==digest(paths['conversion'])
        assert digest(paths['metrics'])==ref[f'{method}_receipt_sha256']
        values = verify_metrics(metrics,seed,delay)
        assert values==ref[method]
        binding = {key:replay[key] for key in ('checkpoint_sha256','binding_receipt_sha256','calibration_sha256')}
        binding['official_gt_sha256'] = ground_truth_pin(conversion)
        producer = replay['task']
        if producer not in producers:
            task = client.get_task(producer)
            assert task['status']=='completed'
            producers[producer] = (task,worker_inputs(task),{
                path:hashlib.sha256(source.encode()).hexdigest()
                for path,source in worker_inputs(task,'OVERRIDES').items()})
        task, inputs, sources = producers[producer]
        assert metadata_for(task,f'{method}-{group}')['hash']==replay['artifact_sha256']
        binding['native_cache_and_schedule_archive'] = inputs['native_assets']['sha256']
        binding['bound_pair_model_archive'] = inputs['models'][seed]['sha256']
        records[group] = dict(metrics=values,shared_inputs=binding,
                              receipt_sha256={key:digest(path) for key,path in paths.items()},
                              replay_task=producer,replay_source_sha256=sources)
        if pooled is not None:
            stats = json.loads(aux.read_bytes())
            assert digest(aux)==pooled['method_receipts'][str(group)]
            assert stats['method'].lower()==method and stats['protocol']==PROTOCOL
            assert stats['group']==group and stats['frames']==1993 and len(stats['per_sequence'])==9
            assert stats['formal_receipt_sha256']==ref[f'{method}_receipt_sha256']
            assert stats['native_archive_sha256']==metrics['archive_sha256']
            records[group].update(auxiliary=stats['metrics'],auxiliary_receipt_sha256=digest(aux))
            auxiliary[group] = aux
        if delay==200:
            records[group]['vehicle_only_opening_frames'] = opening_frame_hashes(
                folder/'converted/predictions.jsonl',conversion['predictions_sha256'])
    return records,auxiliary


def checked_m4_mechanism(pins, baseline, variant, openings):
    assert digest(M4_MECHANISM)==pins['mechanism_sha256']
    assert digest(M4_BIRTH_READBACK)==pins['birth_readback_sha256']
    evidence=json.loads(M4_MECHANISM.read_bytes())
    birth=json.loads(M4_BIRTH_READBACK.read_bytes())
    assert evidence['reference']==CONTROL and evidence['variant']=='M4'
    assert evidence['birth_readback_sha256']==pins['birth_readback_sha256']
    assert birth['pending_groups']==[] and birth['frames_verified']==17937
    assert [r['group'] for r in evidence['groups']]==[r['group'] for r in birth['verified']]==list(range(9))
    totals={str(d):dict(verified_frames=0,changed_initial_scores=0,crossed_birth_score_gate=0) for d in DELAYS}
    for group, (row,audit) in enumerate(zip(evidence['groups'],birth['verified'],strict=True)):
        seed,delay=SEEDS[group//3],DELAYS[group%3]
        assert row['shared_inputs']==dict(baseline[group]['shared_inputs'],seed=seed,delay_ms=delay)
        assert baseline[group]['shared_inputs']==variant[group]['shared_inputs']
        assert [r['method'] for r in row['sources']]==[CONTROL,'m4']
        for record, source in zip((baseline[group],variant[group]),row['sources'],strict=True):
            assert source['task']==record['replay_task']
            for key in ('replay','conversion'):
                assert source[key+'_sha256']==record['receipt_sha256'][key]
        assert audit['replay_receipt_sha256']==variant[group]['receipt_sha256']['replay']
        assert audit['frames']==1993
        assert row['changed_initial_scores']==audit['births_with_changed_initial_score']
        assert row['crossed_birth_score_gate']==audit['births_changed_at_threshold']
        totals[str(delay)]['verified_frames']+=audit['frames']
        totals[str(delay)]['changed_initial_scores']+=row['changed_initial_scores']
        totals[str(delay)]['crossed_birth_score_gate']+=row['crossed_birth_score_gate']
        if delay==200:
            assert row['byte_equal_vehicle_only_openings']==openings[group]
    equal=sum(map(len,openings.values()))
    assert totals==evidence['by_delay'] and equal==evidence['equal_vehicle_only_opening_frames']
    return dict(receipt=M4_MECHANISM.name, by_delay=totals, equal_vehicle_only_opening_frames=equal)


def join_if_ready():
    sources = {method:source_pins(method) for method in (CONTROL,*VARIANTS)}
    if not sources[CONTROL] or not any(sources[method] for method in VARIANTS):
        return
    sources = {method:pin for method,pin in sources.items() if pin}
    if OUTPUT.exists():
        previous = json.loads(OUTPUT.read_bytes())
        if (previous.get('kind')==KIND and previous['sources']==sources
                and 'single_source_start_comparison' in previous
                and previous.get('sequence_metrics_recomputed') is True):
            return OUTPUT
    client = CoverageReader()
    baseline, reference_aux = read_method(CONTROL,sources[CONTROL],client)
    peers, openings = {}, {}
    for method in VARIANTS:
        if method not in sources:
            continue
        peer, aux = read_method(method,sources[method],client)
        assert all(peer[g]['shared_inputs']==baseline[g]['shared_inputs'] for g in range(9))
        matches = {}
        for group in (2,5,8):
            control = baseline[group]['vehicle_only_opening_frames']
            candidate = peer[group]['vehicle_only_opening_frames']
            assert control.keys()==candidate.keys()
            matches[group] = sorted(sequence for sequence in control if control[sequence]==candidate[sequence])
        openings[method] = matches
        path = pooled_summary(method,aux,reference_aux,reference_method=CONTROL) if aux and reference_aux else None
        stats = json.loads(path.read_bytes()) if path else None
        effects = {}
        for offset,delay in enumerate(DELAYS):
            groups = range(offset,9,3)
            native = {}
            for metric in FIELDS:
                values = [peer[g]['metrics'][metric]-baseline[g]['metrics'][metric] for g in groups]
                native[metric] = dict(mean=mean(values),sample_sd=stdev(values))
            effects[delay] = dict(native=native)
            if stats:
                auxiliary = stats['by_delay'][str(delay)]
                for metric in AUX_FIELDS:
                    observed = mean(peer[g]['auxiliary'][metric]-baseline[g]['auxiliary'][metric] for g in groups)
                    assert math.isclose(auxiliary[metric]['effect'],observed,rel_tol=0,abs_tol=1e-12)
                effects[delay]['auxiliary'] = auxiliary
        peers[method] = dict(records=peer,by_delay=effects)
        if method == 'm4' and 'mechanism_sha256' in sources[method]:
            peers[method]['mechanism'] = checked_m4_mechanism(sources[method],baseline,peer,matches)
        error_effects = matched_error_effects(method,baseline,peer,sources)
        if error_effects:
            peers[method]['matched_recall_amota_errors'] = error_effects
        if path:
            peers[method].update(bootstrap_sha256=digest(path),bootstrap_path=path.name,
                                 sequence_examples=sequence_examples(reference_aux, aux))

    lines = ['# V2V 配对跟踪消融', '',
        '每种改动按相同种子、延迟档和九条官方 test 序列与 learned+CI 配对。逐组核对缓存与排程归档、配对权重、校准和固定 GT。'
        '变化量为改动方法减 learned+CI。', '',
        '| 改动 | 延迟（ms） | ΔAMOTA | ΔAMOTP | ΔsAMOTA |',
        '|---|---:|---:|---:|---:|']
    for method, peer in peers.items():
        for delay, effect in peer['by_delay'].items():
            cells = ' | '.join(f'{effect["native"][k]["mean"]:+.5f} ± {effect["native"][k]["sample_sd"]:.5f}' for k in FIELDS)
            lines.append(f'| {VARIANTS[method]} | {delay} | {cells} |')
    lines.extend(['', '## AMOTA 误差贡献', '',
        '按共同目标召回档位分解三种子平均差值，余项来自单方达到的召回档位。','',
        '| 改动 | 延迟（ms） | FP | FN | IDS | 单方召回档位 | ΔAMOTA |',
        '|---|---:|---:|---:|---:|---:|---:|'])
    for method, peer in peers.items():
        for delay, values in peer.get('matched_recall_amota_errors', {}).get('by_delay', {}).items():
            keys = ('FP','FN','IDS','unmatched_target_contribution','variant_minus_control_AMOTA')
            lines.append(f'| {VARIANTS[method]} | {delay} | ' + ' | '.join(f'{values[k]:+.5f}' for k in keys) + ' |')
    lines.extend(['', '辅助指标使用 10,000 次逐序列配对重采样，报告差值和 95% 百分位区间。','',
        '| 改动 | 延迟（ms） | ΔHOTA | ΔAssA | ΔDetA | ΔIDF1 |',
        '|---|---:|---:|---:|---:|---:|'])
    for method, peer in peers.items():
        for delay, effect in peer['by_delay'].items():
            if 'auxiliary' not in effect:
                continue
            cells = []
            for k in AUX_FIELDS:
                val = effect['auxiliary'][k]
                cells.append(f'{val["effect"]:+.5f} [{val["lower95"]:+.5f}, {val["upper95"]:+.5f}]')
            lines.append(f'| {VARIANTS[method]} | {delay} | ' + ' | '.join(cells) + ' |')
    if 'm2' in openings:
        equal = sum(len(sequences) for sequences in openings['m2'].values())
        lines.extend(['', f'200 ms 档下，M2 与 learned+CI 的 27 个车端单源起始帧中，'
                           f'{equal} 个转换后预测帧逐字节一致。'])
    mechanism = peers.get('m4',{}).get('mechanism')
    if mechanism:
        lines.extend(['', '## M4 出生分数复核', '',
                      f'200 ms 档有 {mechanism["equal_vehicle_only_opening_frames"]}/27 个仅车端首帧的预测逐字节一致。',
                      '', '| 延迟（ms） | 复核帧数 | 初始分数变化 | 越过出生门槛 |',
                      '|---:|---:|---:|---:|'])
        for delay, values in mechanism['by_delay'].items():
            lines.append(f'| {delay} | {values["verified_frames"]:,} | {values["changed_initial_scores"]:,} | {values["crossed_birth_score_gate"]:,} |')
        lines.extend(['', '[逐组出生分数与配对证据](m4-native-pair-mechanism-comparison.json)'])
    lines.extend(['', '## 序列级正负案例', '',
                  '每档按三个种子的平均 ΔHOTA 选择最大正差与最小负差。表中数值为所选序列内的三种子平均差值，'
                  '逐种子结果见 [配对证据](native-pair-ablation-comparison.json)。', '',
                  '| 改动 | 延迟（ms） | 案例 | 序列 | 帧数 | ΔHOTA | ΔAssA | ΔDetA | ΔIDF1 |',
                  '|---|---:|---|---|---:|---:|---:|---:|---:|'])
    for method, peer in peers.items():
        for delay, examples in peer.get('sequence_examples', {}).items():
            by_sequence = {row['sequence']: row for row in examples['all_sequences']}
            for side, label in (('positive', '最大正差'), ('negative', '最大负差')):
                row = by_sequence.get(examples[side])
                if row is None:
                    lines.append(f'| {VARIANTS[method]} | {delay} | {label} | 无 | — | — | — | — | — |')
                    continue
                cells = ' | '.join(f'{row["mean_delta"][metric]:+.5f}' for metric in AUX_FIELDS)
                lines.append(f'| {VARIANTS[method]} | {delay} | {label} | {row["sequence"]} | {row["frames"]} | {cells} |')
    output = dict(kind=KIND,control=CONTROL,sources=sources,control_records=baseline,contrasts=peers,
                  sequence_metrics_recomputed=True,
                  single_source_start_comparison=openings)
    pending = OUTPUT.with_suffix('.partial')
    pending.write_text(json.dumps(output,indent=2)+'\n')
    OUTPUT.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    pending.replace(OUTPUT)
    print(OUTPUT,flush=True)
    return OUTPUT


if __name__ == '__main__':
    join_if_ready()
