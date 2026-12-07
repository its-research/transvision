"""Full registered-byte readback and strictly scoped boundary acceptance."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import tarfile
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
PACKAGE_SHA = 'c02223e302b746532349e4b080f58353419635d0ac73445a69055ce234e1537c'
ENTRY_SHA = 'dcbdce55ee5e1929eec304566b1e752ae0c1f4b2a25089438a275b8e0c3ab40d'
CODEC_SHA = '00cfb4ab78ac3a63dad186bcdbca15d8760b2bcb5258ef76d9c735389b45b4c4'
PLAN_SHA = 'eb1b14fe46aa99e7696e9fbfe1832fc00cb5b0a6ce1edc3ba6a0440000eb2c62'
MANIFEST_SHA = 'bec9c6a6a999ffdfc1ddfdd0abb3aa4ca9ad1a07f634fcb95ed1a2d30c9ebaec'


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def validate_result(summary, boundary, lines, boundary_sha):
    assert summary['full_pipeline_boundary_qualified'] is True
    assert summary['boundary_package_SHA256'] == PACKAGE_SHA
    assert summary['boundary_report_SHA256'] == boundary_sha
    assert summary['eight_card_runtime_qualified'] is False
    assert summary['native_model_execution_started'] is False
    assert summary['teacher_modified'] is False
    assert boundary['passed'] is True and boundary['entry_sha256'] == ENTRY_SHA
    assert boundary['batches'] == 64 and boundary['samples'] == 384 and boundary['batch_size'] == 6
    assert boundary['full_frozen_dataset_pipeline_executed'] is True
    for name in ['full_training_admitted', 'native_eight_rank_qualified',
                 'original_192_worker_concurrency_tested', 'model_step_run',
                 'worker_RNG_replay_claimed', 'OOM_fixed']:
        assert boundary[name] is False
    assert boundary['source_admission'] == {'source_files': 132, 'input_members': 4402,
        'plan_sha256': PLAN_SHA, 'input_manifest_sha256': MANIFEST_SHA, 'codec_sha256': CODEC_SHA}
    versions = boundary['runtime']
    assert versions['python'].startswith('3.8.') and versions['torch'] == '1.13.0+cu116'
    assert versions['mmcv'] == '1.7.1' and versions['mmdet'] == '2.28.2'
    records = boundary['records']
    assert lines == records and len(records) == 64
    expected = {(side, rank, batch) for side in ['vehicle-side', 'infrastructure-side']
                for rank in range(8) for batch in range(4)}
    found = set()
    for row in records:
        key = (row['side'], row['sampler_rank'], row['batch_index'])
        assert key in expected and key not in found
        found.add(key)
        for flag in ['all_fields_and_layout_byte_equal', 'RNG_unchanged', 'non_image_objects_preserved']:
            assert row[flag] is True
        assert row['image_shape'] == [6, 1, 3, 544, 960]
        assert row['raw_bytes'] == 37601280 and 0 < row['wire_bytes'] <= row['raw_bytes']
        assert row['codec'] in ['raw', 'zlib1']
        for name in ['pack_seconds', 'unpack_seconds', 'pipeline_and_collate_seconds']:
            assert type(row[name]) in [int, float] and 0 <= row[name] < float('inf')
        for name in ['batch_sha256', 'request_sha256']:
            assert len(row[name]) == 64 and all(c in '0123456789abcdef' for c in row[name])
    assert found == expected
    return {'batches': 64, 'samples': 384,
            'raw_image_bytes': sum(r['raw_bytes'] for r in records),
            'wire_image_bytes': sum(r['wire_bytes'] for r in records),
            'full_pipeline_boundary_byte_and_RNG_checks_passed': True,
            'eight_rank_model_qualified': False, 'OOM_fixed': False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task-id', required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if __import__('sys').flags.optimize:
        raise RuntimeError('enabled assertions required for independent collection')
    out = args.output.absolute()
    assert out.is_relative_to('/Volumes/Data/test/recover-before-fuse')
    assert not any(p.is_symlink() for p in [out, *out.parents])
    out.mkdir(exist_ok=False)
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    task = Task.get_task(task_id=args.task_id)
    task.reload()
    status = str(task.status)
    assert status in ['completed', 'failed', 'stopped'], 'preserve live task; collect after terminal only'
    pins = []
    for name in ['qualification-result', 'memory-watch', 'partial-or-complete-rank-reports']:
        if name not in task.artifacts:
            continue
        artifact = task.artifacts[name]
        u = urlsplit(artifact.url)
        assert u.scheme == 'http' and u.hostname == '10.100.34.118' and u.port == 8081
        suffix = '.tar.gz' if name == 'partial-or-complete-rank-reports' else ('.jsonl' if name == 'memory-watch' else '.json')
        target = out / (name + suffix)
        h = hashlib.sha256(); size = 0
        with requests.get(artifact.url, headers=Session().add_auth_headers({'Accept-Encoding': 'identity'}),
                          stream=True, allow_redirects=False, timeout=(15, 120)) as response:
            response.raise_for_status(); response.raw.decode_content = False
            with target.open('xb') as stream:
                for block in iter(lambda: response.raw.read(1024 ** 2), b''):
                    stream.write(block); h.update(block); size += len(block)
        assert size == artifact.size and h.hexdigest() == artifact.hash and sha(target) == artifact.hash
        pins.append({'name': name, 'path': str(target), 'bytes': size, 'sha256': artifact.hash})
        (out / 'registered-artifact-readback.json').write_text(json.dumps(pins, indent=2) + '\n')
    assert status == 'completed', 'failure outputs preserved; never retry automatically'
    assert len(pins) == 3, 'complete artifact set required'
    preparation = json.loads((HERE / 'boundary-package-preparation.json').read_bytes())
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == preparation['bootstrap_sha256']
    assert task.data.last_worker == 'ubuntu26-2:gpu0,1,2,3,4,5,6,7'
    assert task.get_parameters()['General/boundary_once_authorized'] == 'yes'
    wanted = {'boundary-output/boundary-result.json', 'boundary-output/boundary-batches.jsonl','boundary-output/original-vs-fused-prefix-pair.json'} | {'boundary-output/'+phase+'/'+name for phase in ['baseline','candidate'] for name in ['boundary-result.json','boundary-batches.jsonl']}
    recovered = {}
    with tarfile.open(out / 'partial-or-complete-rank-reports.tar.gz') as archive:
        for member in archive:
            name = str(Path(member.name))
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            if member.isdir():
                continue
            assert member.isfile() and name in wanted and name not in recovered
            raw = archive.extractfile(member).read()
            assert len(raw) == member.size
            target = out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as f:
                f.write(raw)
            recovered[name] = target
    assert set(recovered) == wanted
    bp = recovered['boundary-output/boundary-result.json']
    boundary = json.loads(bp.read_bytes())
    lines = [json.loads(x) for x in recovered['boundary-output/boundary-batches.jsonl'].read_text().splitlines()]
    summary = json.loads((out / 'qualification-result.json').read_bytes())
    result = validate_result(summary, boundary, lines, sha(bp))
    pair_path=recovered['boundary-output/original-vs-fused-prefix-pair.json']
    pair=json.loads(pair_path.read_bytes())
    assert pair['passed'] and pair['all_recursive_fingerprints_and_RNG_equal']
    assert pair['fingerprint_comparisons']==dict(calls=256,complete_batch_calls=192)
    assert pair['source_pins']==json.loads((HERE/'pair-source-pins.json').read_bytes())
    assert pair['old_digest_source_independently_retained'] and not pair['model_step_run'] and not pair['original192worker_memory_qualified'] and not pair['OOM_fixed']
    assert summary['original_vs_fused_prefix_pair_qualified'] and summary['original_vs_fused_prefix_pair_SHA256']==sha(pair_path)
    from validate_complete_pipeline_pair import validate_pair
    phases={phase:json.loads(recovered['boundary-output/'+phase+'/boundary-result.json'].read_bytes()) for phase in ['baseline','candidate']}
    phase_lines={phase:[json.loads(line) for line in recovered['boundary-output/'+phase+'/boundary-batches.jsonl'].read_text().splitlines()] for phase in phases}
    report_hashes={phase:sha(recovered['boundary-output/'+phase+'/boundary-result.json']) for phase in phases}
    assert recovered['boundary-output/candidate/boundary-result.json'].read_bytes()==bp.read_bytes()
    assert phase_lines['candidate']==lines
    pair_proof=validate_pair(pair,phases,phase_lines,report_hashes)
    result['original_vs_fused_pipeline_pair']=pair_proof
    proof = dict(result, task_id=task.id, task_status=status,
        at=datetime.datetime.now().astimezone().isoformat(), source_artifacts=pins,
        boundary_report_SHA256=sha(bp), actual_wall_seconds=boundary['wall_seconds'],
        CPU_seconds=boundary['process_cpu_seconds'], complete_registered_bytes_SHA_readback=True,
        full_training_admitted=False, collector_sha256=sha(__file__))
    (out / 'complete-Linux-boundary-readback.json').write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
