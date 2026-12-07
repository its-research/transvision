"""Posthoc same-frame geometry; frozen50m/2m protocol, not native metrics."""
from pathlib import Path
from decimal import Decimal, localcontext
import datetime
import hashlib
import json
import math
import zipfile

BASE = Path('/Volumes/Data/test/recover-before-fuse')
DOC = BASE / 'local-workspace/transvision/docs/recover-before-fuse'
CASE = BASE / 'seed3407-protocol-eligible-witness-0001-16-20261025'
DIAGNOSTIC = DOC / 'SPD-seed3407-full-train-GT-assignment-diagnostic-current.json'
ARCHIVE = BASE / 'artifacts/spd-mht-k4-gt-source-recovery-20260929/V2X-Seq-SPD.zip'


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def solve(matrix, gt_count):
    """Maximum cardinality, then minimum exact sum of represented float costs.

    Successive shortest residual paths; independently verify no augmenting path
    or negative-cost cycle remains. Decimal arithmetic only sums fixed distances.
    """
    with localcontext() as ctx:
        ctx.prec = 80
        n, m = len(matrix), gt_count
        source, sink = n + m, n + m + 1
        graph = [[] for _ in range(sink + 1)]
        pair_edges = []

        def add(u, v, cost):
            forward = [v, len(graph[v]), 1, cost]
            backward = [u, len(graph[u]), 0, -cost]
            graph[u].append(forward)
            graph[v].append(backward)
            return forward

        for i in range(n):
            add(source, i, Decimal(0))
        for j in range(m):
            add(n + j, sink, Decimal(0))
        for i, row in enumerate(matrix):
            assert len(row) == m
            for j, distance in enumerate(row):
                assert math.isfinite(distance) and distance >= 0
                if distance < 2.0:
                    pair_edges.append((i, j, distance, add(i, n + j, Decimal.from_float(distance))))
        while True:
            dist, parent = [None] * len(graph), [None] * len(graph)
            dist[source] = Decimal(0)
            for _ in range(len(graph)-1):
                changed = False
                for u, edges in enumerate(graph):
                    if dist[u] is None:
                        continue
                    for ei, edge in enumerate(edges):
                        v, reverse, capacity, cost = edge
                        candidate = dist[u] + cost
                        if capacity and (dist[v] is None or candidate < dist[v]):
                            dist[v], parent[v], changed = candidate, (u, ei), True
                if not changed:
                    break
            if dist[sink] is None:
                break
            v, seen = sink, set()
            while v != source:
                assert v not in seen
                seen.add(v)
                u, ei = parent[v]
                edge = graph[u][ei]
                edge[2] -= 1
                graph[v][edge[1]][2] += 1
                v = u
        # Exact residual cycle optimality check over the fixed distance graph.
        dist = [Decimal(0)] * len(graph)
        for iteration in range(len(graph)):
            changed = False
            for u, edges in enumerate(graph):
                for v, reverse, capacity, cost in edges:
                    if capacity and dist[v] > dist[u] + cost:
                        dist[v], changed = dist[u] + cost, True
            if not changed:
                break
            assert iteration < len(graph)-1, 'negative residual cycle'
        pairs = [(i, j, distance) for i, j, distance, edge in pair_edges if edge[2] == 0]
        assert len({i for i, j, d in pairs}) == len({j for i, j, d in pairs}) == len(pairs)
        return pairs


def transform(calibration, point):
    r, t = calibration['rotation'], calibration['translation']
    assert len(r) == len(t) == 3 and all(len(row) == 3 for row in r)
    return [math.fsum(float(r[i][j]) * point[j] for j in range(3)) + float(t[i][0]) for i in range(3)]


def main():
    assert not __import__('sys').flags.optimize
    out = CASE / 'posthoc-fixed-protocol-geometry'
    assert not out.exists()
    assert sha(DIAGNOSTIC) == 'b8be30dc8be87267d41e0d892a46f527b9fb487fb04ab134fc2932d3330e7752'
    assert sha(ARCHIVE) == '10bbf7130114e693cda8c99c6f3e0f88949b2224be9725a268cd5ee3825c97c1'
    witness = CASE / 'independent-frontier-to-output-witness.json'
    paired = CASE / 'same-state-branch-comparison/independent-same-state-output-comparison.json'
    assert sha(witness) == '14bfc97c6bbab52977ad9b50d3a5030154d86d3840727620faa905283c909022'
    assert sha(paired) == '5da5f38630f061d648be837a04132808ff1e6bb939fb932f3a93b0e054cd2591'
    p = json.loads((CASE / 'event16-prediction.json').read_bytes())
    assert digest({k:v for k,v in p.items() if k != 'commit_sha256'}) == p['commit_sha256']
    sequence = next(r for r in json.loads(DIAGNOSTIC.read_bytes())['results'] if r['sequence'] == '0001')
    record = next(r for r in sequence['events'] if r['event'] == 16)
    previous = next(r for r in sequence['events'] if r['event'] == 15)
    assert p['frame_id'] == record['frame'] == '000227' and p['commit_sha256'] == record['prediction_commit']
    members = {}
    with zipfile.ZipFile(ARCHIVE) as z:
        for key, member in [('GT','cooperative/label/000227.json'),
                            ('lidar','vehicle-side/calib/lidar_to_novatel/000227.json'),
                            ('world','vehicle-side/calib/novatel_to_world/000227.json')]:
            raw = z.read('V2X-Seq-SPD/' + member)
            assert hashlib.sha256(raw).hexdigest() == record['members_sha256'][key]
            members[key] = json.loads(raw)
    world, lidar = members['world'], members['lidar'].get('transform', members['lidar'])
    ego = [float(v[0]) for v in world['translation']]
    assert len({g['track_id'] for g in members['GT']}) == len(members['GT'])
    gt = []
    for g in members['GT']:
        assert int(g['veh_pointcloud_timestamp']) == p['box_reference_timestamp_us']
        if g['type'] not in ('Car','Truck','Van','Bus'):
            continue
        xyz = transform(world, transform(lidar, [float(g['3d_location'][k]) for k in ('x','y','z')]))
        if math.hypot(xyz[0]-ego[0], xyz[1]-ego[1]) < 50:
            gt.append((g['track_id'], xyz))
    selected_component = json.loads((CASE / 'same-state-branch-comparison/selected-fresh-outputs.json').read_bytes())
    control_component = json.loads((CASE / 'same-state-branch-comparison/old-output-extension-fresh-outputs.json').read_bytes())
    selected_ids = {r['track_id'] for r in selected_component}
    unchanged = [r for r in p['predictions'] if r['track_id'] not in selected_ids]
    assert len(unchanged) + len(selected_component) == len(p['predictions'])
    control = unchanged + control_component
    assert len({r['track_id'] for r in control}) == len(control)

    def evaluate(rows):
        pred = [r for r in rows if r['class_label'] == 'car' and math.hypot(r['mean'][0]-ego[0],r['mean'][1]-ego[1]) < 50]
        matrix = [[math.hypot(r['mean'][0]-xyz[0],r['mean'][1]-xyz[1]) for tid, xyz in gt] for r in pred]
        pairs = solve(matrix, len(gt))
        pi, gi = {i for i,j,d in pairs}, {j for i,j,d in pairs}
        return dict(ROI_prediction_count=len(pred), ROI_GT_count=len(gt), matched_pairs=len(pairs),
                    distance_sum_m=math.fsum(d for i,j,d in pairs),
                    matches=[dict(prediction_id=pred[i]['track_id'], GT_id=gt[j][0], distance_m=d) for i,j,d in pairs],
                    unmatched_predictions=[r['track_id'] for i,r in enumerate(pred) if i not in pi],
                    unmatched_GT=[tid for j,(tid,xyz) in enumerate(gt) if j not in gi],
                    maximum_cardinality_and_minimum_represented_distance_certified=True)

    selected, counterfactual = evaluate(p['predictions']), evaluate(control)
    assert selected['ROI_prediction_count'] == record['ROI_prediction_count']
    assert selected['ROI_GT_count'] == record['ROI_GT_count']
    assert abs(selected['distance_sum_m']-record['distance_sum_m']) <= 1e-10
    assert {(r['prediction_id'],r['GT_id']) for r in selected['matches']} == {(r['prediction_id'],r['GT_id']) for r in record['matches']}
    targets = json.loads(paired.read_bytes())['recovered_target_ids']
    assert len(targets) == 3
    target_match = [r for r in selected['matches'] if r['prediction_id'] in targets]
    target_gt = {r['GT_id'] for r in target_match}
    control_target_gt = [r for r in counterfactual['matches'] if r['GT_id'] in target_gt]
    previous_target_gt = [r for r in previous['matches'] if r['GT_id'] in target_gt]
    result = dict(
        at=datetime.datetime.now().astimezone().isoformat(), reader_sha256=sha(Path(__file__)),
        source_witness_sha256=sha(witness), paired_output_sha256=sha(paired),
        original_diagnostic_sha256=sha(DIAGNOSTIC), original_archive_sha256=sha(ARCHIVE),
        original_members_sha256=record['members_sha256'], sequence='0001', event_ordinal=16, frame='000227',
        selected_case_before_GT_quality='First eligible candidate in all642 deterministic class/ROI screen',
        protocol=dict(classes=['Car','Truck','Van','Bus'], predicted_class='car', strict_ROI_XY_m=50, strict_match_XY_m=2),
        selected_actual_frame=selected, same_state_one_component_control=counterfactual,
        other_components_unchanged=True, unchanged_other_prediction_rows_sha256=digest(unchanged),
        selected_original_full_frame_matching_reproduced=True,
        recovered_target_identities=targets, recovered_target_geometric_matches=target_match,
        control_matches_to_same_GT=control_target_gt, previous_actual_frame_matches_to_same_GT=previous_target_gt,
        limitations=['Single-frame conditional intervention at one selected train case, not a counterfactual replay trajectory.',
                     'Geometric diagnostic counts are not official FP/FN/IDS/HOTA or proof of physical identity correctness.',
                     'Original archive bytes and members are bound; publisher release identity is not newly verified.',
                     'No same-resource, overall recovery-advantage, full F or A-K acceptance.'],
        official_metrics_accepted=False, recovery_advantage_proven=False, full_F_accepted=False, full_A_K_accepted=False)
    out.mkdir()
    with (out/'single-frame-conditional-geometric-diagnostic.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(dict(report=str(out/'single-frame-conditional-geometric-diagnostic.json'),
                          sha256=sha(out/'single-frame-conditional-geometric-diagnostic.json'),
                          selected={k:selected[k] for k in ['ROI_prediction_count','ROI_GT_count','matched_pairs','distance_sum_m']},
                          control={k:counterfactual[k] for k in ['ROI_prediction_count','ROI_GT_count','matched_pairs','distance_sum_m']},
                          recovered_target_match=target_match, control_same_GT=control_target_gt,
                          previous_same_GT=previous_target_gt)))


if __name__ == '__main__':
    main()
