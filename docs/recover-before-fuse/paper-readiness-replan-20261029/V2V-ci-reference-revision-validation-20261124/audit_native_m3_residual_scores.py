"""Independently check native M3's residual-score intervention in registered replay archives."""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import Request

from collect_native_clearml import CoverageReader, OUT, metadata_for
from collect_native_m1 import ROOT, download_verified, file_digest
from tools.event_track_v2x.audit_mechanism_replay_v2 import validate_hypotheses


def retained_archive(client, metadata, group):
    cache = OUT/'m3/residual-archive-downloads'
    cache.mkdir(parents=True, exist_ok=True)
    packed = cache/f'cohort{group}.tar.gz'
    if not packed.exists():
        download_verified(client, metadata, packed)
        return packed
    expected = metadata['content_size']
    offset = packed.stat().st_size
    if offset < expected:
        uri = urlsplit(metadata['uri'])
        assert uri.scheme == 'http' and uri.netloc in {'10.100.34.118:8081', '10.100.35.118:8081'}
        assert not uri.query and not uri.fragment
        request = Request(uri.geturl(), headers={'Authorization': client.authorization,
            'Accept-Encoding': 'identity', 'Range': f'bytes={offset}-'})
        with client.opener.open(request, timeout=120) as source:
            assert source.status == 206
            assert source.headers['Content-Range'] == f'bytes {offset}-{expected-1}/{expected}'
            with packed.open('ab') as output:
                while block := source.read(4 << 20):
                    offset += len(block)
                    assert offset <= expected
                    output.write(block)
    assert packed.stat().st_size == expected and file_digest(packed) == metadata['hash']
    return packed


def scan(group, task_id):
    client = CoverageReader()
    task = client.get_task(task_id)
    assert task['status'] == 'completed'
    meta = metadata_for(task, f'm3-{group}')
    prior = OUT/'m3'/f'cohort{group}'/'independent-replay.json'
    receipt = json.loads(prior.read_bytes())
    assert (receipt['method'], receipt['cohort'], receipt['task']) == ('M3', group, task_id)
    assert receipt['artifact_sha256'] == meta['hash']
    seen = set()
    frames = openings = residual = unattenuated = zero_weights = 0
    packed = retained_archive(client, meta, group)
    with TemporaryDirectory(dir=OUT, prefix='m3-residual-readback-') as scratch:
        root = Path(scratch)
        with tarfile.open(packed, 'r|gz') as archive:
            for member in archive:
                if member.name == 'output/association.jsonl':
                    assert member.isfile()
                    with archive.extractfile(member) as source, (root/'association.jsonl').open('xb') as out:
                        shutil.copyfileobj(source, out)
                if member.name == 'output/diagnostic.jsonl':
                    assert member.isfile()
                    with (root/'association.jsonl').open('rb') as association, archive.extractfile(member) as diagnostics:
                        for raw_association, raw_diagnostic in zip(association, diagnostics, strict=True):
                            a, d = json.loads(raw_association), json.loads(raw_diagnostic)
                            sequence = d['sequence_id']
                            assert d['mode'] == 'M3' and d['kind'] == 'tracking_mechanism_v2_frame'
                            assert (sequence, d['frame_id']) == (a['sequence_id'], a['frame_id'])
                            assert d['association_frame_sha256'] == hashlib.sha256(raw_association.rstrip(b'\n')).hexdigest()
                            assert d['source_available'] in ([True, True], [True, False])
                            if not d['source_available'][1]:
                                assert sequence not in seen and d['selected_detections'][1] == 0
                                openings += 1
                            seen.add(sequence)
                            try:
                                validate_hypotheses(a, d, d['selected_detections'], 'M3',
                                                    permit_binary64_underflow=True)
                            except ValueError as error:
                                raise ValueError(f'cohort {group}, {sequence}/{d["frame_id"]}: {error}') from error
                            zero_weights += sum(h['weight'] == 0 for h in a['hypotheses'])
                            for node in d['nodes']:
                                if node['kind'] == 'road_residual':
                                    assert node['score'] == node['original_score']
                                    residual += 1
                                    unattenuated += node['score'] - node['unmatched_mass'] * node['original_score'] > 1e-12
                            frames += 1
                            if frames % 250 == 0:
                                print('M3_RESIDUAL_READBACK_STEP', group, frames, receipt['events'], flush=True)
                    break
    assert frames == receipt['events'] == 1993 and len(seen) == receipt['sequences'] == 9
    assert openings == receipt['single_source_starts'] == (9 if group % 3 == 2 else 0)
    assert 0 < unattenuated <= residual
    print('M3_RESIDUAL_READBACK_COMPLETE', group, frames, residual, unattenuated, zero_weights, flush=True)
    return dict(group=group, task=task_id, archive_sha256=meta['hash'], replay_receipt_sha256=file_digest(prior),
                frames=frames, single_source_starts=openings, road_residual_nodes=residual,
                nodes_higher_than_mass_attenuation=unattenuated,
                zero_weight_assignments_verified_underflow=zero_weights)


def main():
    registry = json.loads((ROOT/'m3-nine-dispatch.json').read_bytes())
    tasks = {group: row['task'] for row in registry for group in row['groups']}
    assert set(tasks) == set(range(9))
    rows = {}
    cache = OUT/'m3/residual-archive-downloads'
    order = sorted(tasks, key=lambda group: (not (cache/f'cohort{group}.tar.gz').exists(), group))
    with ProcessPoolExecutor(3) as pool:
        jobs = {pool.submit(scan, group, tasks[group]): group for group in order}
        for job in as_completed(jobs):
            group = jobs[job]
            try:
                rows[group] = job.result()
            except (AssertionError, OSError, ValueError) as error:
                print('M3_RESIDUAL_READBACK_FAILURE', group, str(error), flush=True)
    if rows.keys() != tasks.keys():
        raise RuntimeError(f'M3 residual audit missing cohorts {sorted(tasks.keys()-rows.keys())}')
    output = ROOT/'m3-native-residual-score-readback.json'
    script = ROOT.parents[3]/'tools/event_track_v2x/audit_mechanism_replay_v2.py'
    proof = dict(method='M3', scorer_check='original_calibrated_road_residual_score',
                 attenuation_comparison_atol=1e-12,
                 independent_check_sha256=file_digest(script), runner_sha256=file_digest(Path(__file__)),
                 cohorts=[rows[group] for group in sorted(rows)])
    pending = output.with_suffix('.partial')
    pending.write_text(json.dumps(proof, indent=2)+'\n')
    pending.replace(output)


if __name__ == '__main__':
    main()
