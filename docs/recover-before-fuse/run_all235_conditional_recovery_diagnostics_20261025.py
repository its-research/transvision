"""All fixed ROI-eligible candidates: conditional outputs, not alternate replay."""
from pathlib import Path
from collections import OrderedDict, Counter
import argparse
import datetime
import hashlib
import importlib.util
import json
import math
import os
import platform
import sqlite3
import sys
import time
import traceback
import zipfile

sys.dont_write_bytecode = True


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def load(p):
    return json.loads(Path(p).read_bytes())


def write(p, value):
    with Path(p).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def serial(rows):
    return [{k: v.tolist() if hasattr(v, 'tolist') else v for k, v in row.items()} for row in rows]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main():
    assert not sys.flags.optimize
    ap = argparse.ArgumentParser()
    ap.add_argument('--request', type=Path, required=True)
    ap.add_argument('--request-sha256', required=True)
    args = ap.parse_args()
    assert sha(args.request) == args.request_sha256
    request = load(args.request)
    assert sha(Path(__file__)) == request['program_sha256']
    for row in request['sources'].values():
        assert sha(row['path']) == row['sha256']
    out = Path(request['output'])
    assert not out.exists()
    import psutil
    assert psutil.virtual_memory().available > 3 * 1024**3
    assert psutil.disk_usage(out.parent).free > 2 * 1024**3
    oracle = module('all235_frozen_fresh_oracle', request['sources']['fresh_oracle']['path'])
    geometry = module('all235_certified_geometry', request['sources']['geometry']['path'])
    assert oracle.ATOL == oracle.RTOL == 1e-8
    screen = load(request['sources']['screen_summary']['path'])
    rows = [json.loads(line) for line in Path(request['sources']['screen_rows']['path']).read_text().splitlines()]
    chosen = [r for r in rows if r['eligible_visible_identity_count'] > 0]
    assert len(rows) == 728 and len(chosen) == 235
    assert [dict(sequence=r['sequence'], event_ordinal=r['event_ordinal'], component=r['component']) for r in chosen] == screen['eligible_candidate_keys']
    diagnostic = load(request['sources']['diagnostic']['path'])
    certificate = load(request['sources']['matching_certificate']['path'])
    byte_admission = load(request['sources']['byte_admission']['path'])
    assert byte_admission['NN_atol'] == byte_admission['NN_rtol'] == 1e-4
    assert byte_admission['all_registered_bytes_verified'] is True
    assert certificate['diagnostic_sha256'] == request['sources']['diagnostic']['sha256']
    assert certificate['maximum_cardinality_and_minimum_distance_certified'] is True
    diag = {r['sequence']: r for r in diagnostic['results']}
    database_specs = {r['sequence']: r for r in screen['screened_sequence_databases']}
    out.mkdir()
    (out / 'program-source.py').write_bytes(Path(__file__).read_bytes())
    write(out / 'request.json', request)
    began, cpu_began = time.monotonic(), time.process_time()
    completed, reused = [], 0
    db = None
    try:
        with zipfile.ZipFile(request['sources']['archive']['path']) as archive:
            for sid in sorted({r['sequence'] for r in chosen}):
                selected_cases = [r for r in chosen if r['sequence'] == sid]
                spec = database_specs[sid]
                path = Path(spec['path'])
                assert sha(path) == spec['sha256'] == diag[sid]['database_sha256']
                db = sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)
                db.execute('PRAGMA query_only=ON')
                meta = {k: json.loads(v) for k, v in db.execute('SELECT k,v FROM meta')}
                config = meta['config']['state']
                assert meta['sequence_id'] == sid
                diag_events = {r['event']: r for r in diag[sid]['events']}
                cache = OrderedDict()
                current_kernel, current_component = None, None

                def event(ordinal):
                    if ordinal not in cache:
                        row = db.execute('SELECT prediction,audit FROM events WHERE ordinal=?', (ordinal,)).fetchone()
                        assert row is not None
                        cache[ordinal] = json.loads(row[0]), json.loads(row[1])
                        if len(cache) > 4:
                            cache.popitem(last=False)
                    cache.move_to_end(ordinal)
                    return cache[ordinal]

                for candidate in selected_cases:
                    ordinal, component = candidate['event_ordinal'], candidate['component']
                    assert type(component) is int and component > 0
                    case_begin, case_cpu = time.monotonic(), time.process_time()
                    name = f'{sid}-event{ordinal}-component{component}'
                    if (sid, ordinal, component) == ('0001', 135, 110):
                        old_index = load(request['sources']['reused_case_index']['path'])
                        for item in old_index['source_snapshots'] + old_index['evidence']:
                            assert sha(item['path']) == item['sha256']
                        root = Path(request['sources']['reused_case_index']['path']).parent
                        pair = load(root / 'same-state-branch-comparison/independent-same-state-output-comparison.json')
                        geo = load(root / 'posthoc-fixed-protocol-geometry/single-frame-conditional-geometric-diagnostic.json')
                        result = dict(case=candidate, reused_complete_case=True,
                                      reused_index_sha256=request['sources']['reused_case_index']['sha256'],
                                      max_selected_output_error=pair['max_selected_to_stored_absolute_error'],
                                      selected=geo['selected_actual_frame'], control=geo['same_state_one_component_control'],
                                      old_frame_conditional_only=True, physical_benefit_accepted=False)
                        reused += 1
                    else:
                        prediction, audit = event(ordinal)
                        previous_prediction, previous_audit = event(candidate['previous_component_event_ordinal'])
                        current = next(c for c in audit['components'] if c['component'] == component)
                        previous = next(c for c in previous_audit['components'] if c['component'] == component)
                        assert not current['merge_restart'] and not current['expired_output_only']
                        assert audit['rescored_rows'] == []
                        assert geometry.digest({k:v for k,v in prediction.items() if k != 'commit_sha256'}) == prediction['commit_sha256']
                        assert prediction['commit_sha256'] == candidate['prediction_commit']
                        assert prediction['frame_id'] == candidate['frame_id']
                        if current_component != component:
                            current_kernel = None
                            current_kernel = oracle.Kernel(db, component)
                            current_component = component
                        kernel = current_kernel
                        groups, labels = kernel.groups(current['output_handle'])
                        fallback_groups, fallback_labels = kernel.groups(current['fallback_handle'])
                        _, old_labels = kernel.groups(previous['output_handle'])
                        assert len(labels) == len(fallback_labels) == current['nodes']
                        assert fallback_labels[:previous['nodes']] == old_labels
                        projected = tuple(labels[:previous['nodes']])
                        assert projected != tuple(old_labels)
                        assert projected not in {tuple(kernel.groups(r['handle'])[1]) for r in previous['active']}
                        # Independently follow prefix parents, not cached tracker state.
                        def prefix_rows(handle):
                            values, seen = [], set()
                            while handle:
                                assert handle not in seen
                                seen.add(handle)
                                row = db.execute(f'SELECT h,parent,depth,choice,sha FROM pc{component}_prefixes WHERE h=?', (handle,)).fetchone()
                                assert row is not None
                                values.append(row)
                                handle = row[1]
                            values.reverse()
                            assert all(r[2] == i+1 for i,r in enumerate(values))
                            return values
                        path_rows = prefix_rows(current['output_handle'])
                        predecessor = path_rows[previous['nodes']-1]
                        rec = next(r for r in current['recovery_events'] if r['previous_component'] == component)
                        assert rec['current_component'] == rec['previous_component'] == component
                        assert rec['output_handle'] == current['output_handle']
                        assert rec['projection_recipe'] == 'restrict_current_class_to_predecessor_member_map'
                        assert rec['scope'] == 'actual_output_class_outside_previous_active_and_output'
                        assert rec['predecessor_handle'] == predecessor[0] == candidate['original_candidate_predecessor']
                        assert rec['projection_sha256'] == predecessor[4] and rec['projection_nodes'] == previous['nodes']
                        assert rec['previously_unexpanded'] and not rec['previously_discovered']
                        before_clock = previous_prediction['decision_timestamp_us']
                        decision, reference = prediction['decision_timestamp_us'], prediction['box_reference_timestamp_us']
                        found = db.execute(f'SELECT decision_us FROM pc{component}_discovered WHERE h=?', (predecessor[0],)).fetchone()
                        assert found is None or found[0] > before_clock
                        found_now = db.execute(f'SELECT decision_us FROM pc{component}_discovered WHERE h=?', (current['output_handle'],)).fetchone()
                        # Legal action materialization need not insert a search-terminal
                        # discovery row. The original predicate concerns old discovery.
                        if found_now is not None:
                            assert before_clock < found_now[0] <= decision
                        covers = []
                        for region in previous['frontier']:
                            assert region['region_recipe'] == 'prefix_region_minus_retained_terminal_classes_v1'
                            assert geometry.digest({k:v for k,v in region.items() if k != 'region_sha256'}) == region['region_sha256']
                            prefix_labels = kernel.groups(region['handle'])[1]
                            excluded = {tuple(kernel.groups(r['handle'])[1]) for r in region['excluded_leaves']}
                            if projected[:len(prefix_labels)] == tuple(prefix_labels) and projected not in excluded:
                                covers.append(region['region_sha256'])
                        assert len(covers) == 1
                        fallback_path = prefix_rows(current['fallback_handle'])
                        assert fallback_path[previous['nodes']-1][0] == previous['output_handle']
                        assert all(r[3] == -1 for r in fallback_path[previous['nodes']:])
                        assert all(r['node']['information_us'] <= r['node']['arrival_us'] <= decision for gr in (groups, fallback_groups) for rs in gr.values() for r in rs)
                        selected_outputs = kernel.outputs(current['output_handle'], reference, config, sid, decision)
                        control_outputs = kernel.outputs(current['fallback_handle'], reference, config, sid, decision)
                        actual = {p['track_id']:p for p in prediction['predictions']}
                        maximum = 0.
                        for row in selected_outputs:
                            assert row['class_label'] == actual[row['track_id']]['class_label']
                            for key in ('mean','covariance','score'):
                                maximum = max(maximum, oracle.close(actual[row['track_id']][key], row[key]))
                        selected_ids = {p['track_id'] for p in selected_outputs}
                        expected_visible = {identity for identity,value in candidate['visible_affected_identities'].items() if value['original_car_strict50m_ROI']}
                        assert expected_visible and expected_visible <= selected_ids
                        unchanged = [p for p in prediction['predictions'] if p['track_id'] not in selected_ids]
                        controlled = unchanged + serial(control_outputs)
                        assert len(unchanged) + len(selected_outputs) == len(prediction['predictions'])
                        assert len({p['track_id'] for p in controlled}) == len(controlled)
                        original = diag_events[ordinal]
                        assert original['prediction_commit'] == prediction['commit_sha256'] and original['frame'] == prediction['frame_id']
                        members = {}
                        for key, relative in [('GT','cooperative/label/'),('lidar','vehicle-side/calib/lidar_to_novatel/'),('world','vehicle-side/calib/novatel_to_world/')]:
                            raw = archive.read('V2X-Seq-SPD/'+relative+prediction['frame_id']+'.json')
                            assert hashlib.sha256(raw).hexdigest() == original['members_sha256'][key]
                            members[key] = json.loads(raw)
                        world, lidar = members['world'], members['lidar'].get('transform',members['lidar'])
                        ego = [float(v[0]) for v in world['translation']]
                        gt = []
                        assert len({r['track_id'] for r in members['GT']}) == len(members['GT'])
                        for row in members['GT']:
                            assert int(row['veh_pointcloud_timestamp']) == reference
                            if row['type'] not in ('Car','Truck','Van','Bus'):
                                continue
                            xyz = geometry.transform(world,geometry.transform(lidar,[float(row['3d_location'][k]) for k in ('x','y','z')]))
                            if math.hypot(xyz[0]-ego[0],xyz[1]-ego[1]) < 50:
                                gt.append((row['track_id'],xyz))
                        def roi(rows):
                            return [r for r in rows if r['class_label']=='car' and math.hypot(r['mean'][0]-ego[0],r['mean'][1]-ego[1]) < 50]
                        original_roi = roi(prediction['predictions'])
                        assert len(original_roi) == original['ROI_prediction_count'] and len(gt) == original['ROI_GT_count']
                        pred_by_id, gt_by_id = {p['track_id']:p for p in original_roi}, dict(gt)
                        for match in original['matches']:
                            row, xyz = pred_by_id[match['prediction_id']], gt_by_id[match['GT_id']]
                            assert abs(math.hypot(row['mean'][0]-xyz[0],row['mean'][1]-xyz[1])-match['distance_m']) <= 1e-10
                        control_roi = roi(controlled)
                        matrix = [[math.hypot(row['mean'][0]-xyz[0],row['mean'][1]-xyz[1]) for tid,xyz in gt] for row in control_roi]
                        pairs = geometry.solve(matrix,len(gt))
                        pi, gi = {i for i,j,dist in pairs}, {j for i,j,dist in pairs}
                        control_result = dict(ROI_prediction_count=len(control_roi),ROI_GT_count=len(gt),matched_pairs=len(pairs),
                                              distance_sum_m=math.fsum(dist for i,j,dist in pairs),
                                              matches=[dict(prediction_id=control_roi[i]['track_id'],GT_id=gt[j][0],distance_m=dist) for i,j,dist in pairs],
                                              unmatched_predictions=[p['track_id'] for i,p in enumerate(control_roi) if i not in pi],
                                              unmatched_GT=[tid for j,(tid,xyz) in enumerate(gt) if j not in gi])
                        selected_result = dict(original, matched_pairs=len(original['matches']))
                        result = dict(case=candidate,reused_complete_case=False,prior_residual_region_sha256=covers[0],
                                      prior_frontier_to_current_legal_class_checked=True,max_selected_output_error=maximum,
                                      original_ATOL_RTOL=1e-8,selected=selected_result,control=control_result,
                                      selected_component_outputs=serial(selected_outputs),control_component_outputs=serial(control_outputs),
                                      unchanged_other_prediction_rows_sha256=geometry.digest(unchanged),
                                      selected_original_geometric_baseline_reused_with_byte_coordinate_binding=True,
                                      control_maximum_cardinality_minimum_represented_distance_certified=True,
                                      current_selected_discovery_record_us=None if found_now is None else found_now[0],
                                      old_frame_conditional_only=True,physical_benefit_accepted=False)
                    result.update(wall_seconds=time.monotonic()-case_begin,CPU_seconds=time.process_time()-case_cpu)
                    filename = out / (name+'.json')
                    write(filename,result)
                    completed.append(dict(sequence=sid,event_ordinal=ordinal,component=component,path=str(filename),sha256=sha(filename),
                                          reused=result['reused_complete_case'],max_selected_output_error=result['max_selected_output_error'],
                                          selected_matches=result['selected']['matched_pairs'],control_matches=result['control']['matched_pairs'],
                                          selected_predictions=result['selected']['ROI_prediction_count'],control_predictions=result['control']['ROI_prediction_count'],
                                          distance_delta=result['selected']['distance_sum_m']-result['control']['distance_sum_m']))
                    print(json.dumps(dict(stage='conditional_case_complete',sequence=sid,event_ordinal=ordinal,component=component,
                                          completed=len(completed),total=235,reused=reused,wall_seconds=time.monotonic()-began,
                                          CPU_seconds=time.process_time()-cpu_began,RSS_bytes=psutil.Process().memory_info().rss,
                                          max_selected_output_error=result['max_selected_output_error'])),flush=True)
                assert db.total_changes == 0
                db.close()
                db = None
                current_kernel, cache = None, None
                assert sha(path) == spec['sha256']
        assert len(completed)==235 and reused==1 and 'torch' not in sys.modules
        assert sha(args.request)==args.request_sha256 and sha(Path(__file__))==request['program_sha256']
        for source in request['sources'].values():
            assert sha(source['path'])==source['sha256']
        summary=dict(at=datetime.datetime.now().astimezone().isoformat(),complete=True,candidates=235,reused_cases=reused,
                     independently_recomputed_cases=234,case_artifacts=completed,
                     match_count_effects=dict(Counter('more' if r['selected_matches']>r['control_matches'] else 'fewer' if r['selected_matches']<r['control_matches'] else 'equal' for r in completed)),
                     max_selected_output_error=max(r['max_selected_output_error'] for r in completed),atol=1e-8,rtol=1e-8,
                     upstream_factor_NN_atol=1e-4,upstream_factor_NN_rtol=1e-4,
                     request_sha256=args.request_sha256,program_sha256=request['program_sha256'],numpy_version=oracle.np.__version__,platform=platform.platform(),
                     wall_seconds=time.monotonic()-began,CPU_seconds=time.process_time()-cpu_began,
                     scope='235 predeclared nonmerge/unexpired, car50m eligible candidate-component conditional interventions at saved histories; source baseline matching reused',
                     no_statistical_independence_or_benchmark_claim=True,alternate_trajectory_executed=False,
                     recovery_advantage_proven=False,official_metrics_accepted=False,same_resource_accepted=False,full_F_accepted=False,full_A_K_accepted=False)
        write(out/'complete-conditional-diagnostic-summary.json',summary)
        print(json.dumps(dict(stage='all235_conditional_diagnostics_complete',cases=235,reused=1,match_count_effects=summary['match_count_effects'])),flush=True)
    except BaseException:
        if db is not None:
            db.close()
        write(out/'failure.json',dict(at=datetime.datetime.now().astimezone().isoformat(),traceback=traceback.format_exc(),completed_cases=completed,
                                      automatic_retry=False,partial_outputs_preserved=True,teacher_modified=False))
        raise


if __name__=='__main__':
    main()
