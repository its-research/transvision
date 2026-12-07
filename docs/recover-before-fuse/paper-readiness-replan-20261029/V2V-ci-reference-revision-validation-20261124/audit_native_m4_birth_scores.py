"""Check the birth-only score intervention on registered native M4 replay archives."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory

from tools.event_track_v2x.audit_mechanism_replay_v2 import close, validate_hypotheses

STREAMS = ('association.jsonl', 'diagnostic.jsonl', 'predictions.jsonl')
BIRTH_SCORE = 0.3


def verify_frame(association, diagnostic, prediction):
    assert (diagnostic['mode'], diagnostic['kind']) == ('M4', 'tracking_birth_score_v2_frame')
    for row in (association, prediction):
        assert (row['sequence_id'], row['frame_id']) == (diagnostic['sequence_id'], diagnostic['frame_id'])
    assert diagnostic['prediction_commit_sha256'] == prediction['commit_sha256']
    validate_hypotheses(association, diagnostic, prediction['selected_detections'],
                        'M4', permit_binary64_underflow=True)
    nodes = diagnostic['nodes']
    road = 0
    for node in nodes:
        residual = node['kind'] == 'road_residual'
        close(node['birth_effective_score'], node['original_score'] if residual else node['score'])
        road += residual

    predictions = {row['track_id']: row['score'] for row in prediction['predictions']}
    matched = set()
    for row in diagnostic['temporal_assignments']:
        index = row['node_index']
        assert 0 <= index < len(nodes) and index not in matched
        matched.add(index)
        score = nodes[index]['score']
        close(row['node_score'], score)
        close(row['assigned_cost'], 0.5 * row['mahalanobis_squared'] - math.log(max(score, 1e-12)))
        close(predictions[row['track_id']], max(row['prior_score'], score))

    decided = set()
    changed = threshold_crossings = 0
    for row in diagnostic['events']:
        kind = row['event']
        if kind not in ('birth', 'birth_rejected_score'):
            continue
        index = row['node_index']
        assert 0 <= index < len(nodes) and index not in matched and index not in decided
        decided.add(index)
        node = nodes[index]
        effective = node['birth_effective_score']
        close(row['birth_effective_score'], effective)
        close(row['score'], effective)
        close(row['node_score'], node['score'])
        assert (effective >= BIRTH_SCORE) == (kind == 'birth')
        if kind == 'birth':
            close(predictions[row['track_id']], effective)
            changed += effective != node['score']
            threshold_crossings += node['score'] < BIRTH_SCORE
    assert matched | decided == set(range(len(nodes)))
    return road, len(matched), changed, threshold_crossings


def verify_birth_archive(packed, root, group, proof):
    wanted = ('plan.json', *STREAMS)
    with tarfile.open(packed, 'r|gz') as archive:
        for member in archive:
            name = member.name.removeprefix('output/')
            if name in wanted:
                assert member.isfile() and member.name == f'output/{name}'
                with archive.extractfile(member) as src, (root / name).open('xb') as dst:
                    shutil.copyfileobj(src, dst)
    config = json.loads((root / 'plan.json').read_bytes())['configuration']
    assert config['method'] == 'M4' and config['tracking']['birth_score'] == BIRTH_SCORE
    totals = [0, 0, 0, 0]
    sequences = set()
    single_source_starts = step = 0
    with (root / STREAMS[0]).open('rb') as a, (root / STREAMS[1]).open('rb') as d, (root / STREAMS[2]).open('rb') as p:
        for step, (ra, rd, rp) in enumerate(zip(a, d, p, strict=True), 1):
            association, diagnostic, prediction = map(json.loads, (ra, rd, rp))
            assert diagnostic['association_frame_sha256'] == hashlib.sha256(ra.rstrip(b'\n')).hexdigest()
            sequence = diagnostic['sequence_id']
            if diagnostic['source_available'] == [True, False]:
                assert sequence not in sequences and diagnostic['selected_detections'][1] == 0
                single_source_starts += 1
            sequences.add(sequence)
            try:
                counts = verify_frame(association, diagnostic, prediction)
            except (AssertionError, ValueError) as error:
                raise ValueError(f'cohort {group}, {sequence}/{diagnostic["frame_id"]}: {error}') from error
            totals = [accumulated + count for accumulated, count in zip(totals, counts, strict=True)]
            if step % 250 == 0:
                print('M4_BIRTH_READBACK_STEP', group, step, proof['events'], flush=True)
    assert step == proof['events'] == 1993 and len(sequences) == 9
    assert single_source_starts == proof['single_source_starts'] == (9 if group % 3 == 2 else 0)
    print('M4_BIRTH_READBACK_COMPLETE', group, step, *totals, flush=True)
    return dict(group=group, task=proof['task'], archive_sha256=proof['artifact_sha256'], frames=step, single_source_starts=single_source_starts,
                road_residual_nodes=totals[0], temporal_matches=totals[1],
                births_with_changed_initial_score=totals[2], births_changed_at_threshold=totals[3])


def audit(group, task_id):
    from collect_native_clearml import CoverageReader, OUT, metadata_for
    from collect_native_m1 import download_verified, file_digest
    from collect_native_m1_metrics import ensure_conversion

    client = CoverageReader()
    task = client.get_task(task_id)
    assert task['status'] == 'completed'
    metadata = metadata_for(task, f'm4-{group}')
    folder = OUT / 'm4' / f'cohort{group}'
    ensure_conversion(client, folder, group, 'M4')
    prior = folder / 'independent-replay.json'
    proof = json.loads(prior.read_bytes())
    assert (proof['method'], proof['cohort'], proof['task']) == ('M4', group, task_id)
    assert proof['artifact_sha256'] == metadata['hash']
    with TemporaryDirectory(dir=OUT, prefix=f'm4-birth-{group}-') as scratch:
        root = Path(scratch)
        packed = root / 'replay.tar.gz'
        download_verified(client, metadata, packed)
        result = verify_birth_archive(packed, root, group, proof)
    return dict(result, replay_receipt_sha256=file_digest(prior))


def main(groups):
    from collect_native_m1 import ROOT, file_digest

    registry = json.loads((ROOT / 'm4-nine-dispatch.json').read_bytes())
    tasks = {group: row['task'] for row in registry for group in row['groups']}
    if not set(groups) <= set(tasks):
        raise ValueError('requested cohort lacks a registered M4 replay')
    groups = sorted(set(groups))
    with ProcessPoolExecutor(min(3, len(groups))) as pool:
        jobs = [pool.submit(audit, group, tasks[group]) for group in groups]
        rows = [job.result() for job in jobs]
    label = '-'.join(map(str, groups))
    output = ROOT / f'm4-native-birth-score-readback-{label}.json'
    result = dict(method='M4', birth_score=BIRTH_SCORE, runner_sha256=file_digest(Path(__file__)),
                  independent_helper_sha256=file_digest(ROOT.parents[3] / 'tools/event_track_v2x/audit_mechanism_replay_v2.py'),
                  cohorts=rows)
    pending = output.with_suffix('.partial')
    pending.write_text(json.dumps(result, indent=2) + '\n')
    pending.replace(output)
    print(output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('groups', type=int, choices=range(9), nargs='+')
    main(parser.parse_args().groups)
