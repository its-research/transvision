"""Read-only collection of completed full 46-sequence replay; large files external."""
import argparse
import datetime
import importlib.util
import json
import hashlib
import os
import re
from pathlib import Path
import shutil
from urllib.parse import urlparse

TASK_ID = '03225babc6c34e45b56f202190ddfcb0'


def sha(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024**2), b''):
            checksum.update(data)
    return checksum.hexdigest()


def validated_prefetch(directory, registered, submission_sha, collector_sha):
    directory = Path(directory).absolute()
    assert directory.is_relative_to(Path('/Volumes/Data/test/recover-before-fuse'))
    assert not any(p.is_symlink() for p in (directory, *directory.parents))
    path = directory / 'prefetch.json'
    assert path.is_file() and not path.is_symlink()
    proof = json.loads(path.read_text())
    assert proof['task_id'] == TASK_ID
    assert proof['submission_sha256'] == submission_sha and proof['collector_sha256'] == collector_sha
    assert proof['selected_rank_archives_full_byte_readback_complete'] is True
    assert proof['terminal_collection'] is False and proof['scientific_acceptance'] is False
    assert set(proof['registered_artifacts']) == set(proof['downloads'])
    sources = {}
    for name, row in proof['registered_artifacts'].items():
        assert re.fullmatch('replay-rank[0-3]', name)
        assert registered[name] == row
        assert proof['downloads'][name] == {'bytes': row['content_size'], 'sha256': row['hash']}
        source = directory / name
        assert source.is_file() and not source.is_symlink()
        assert source.stat().st_size == row['content_size'] and sha(source) == row['hash']
        sources[name] = source
    return sources, {'path': str(path), 'sha256': sha(path)}


def validate_artifact(row, registered):
    name = row['key']
    if Path(name).name != name or name in ('.', '..') or name in registered:
        raise ValueError('Unsafe or duplicate artifact name')
    if name in ('manifest.json', 'download-receipt.json') or name.endswith('.partial'):
        raise ValueError('Artifact collides with collection evidence')
    if not re.fullmatch('[0-9a-f]{64}', row.get('hash', '')):
        raise ValueError('Missing registered SHA256')
    if type(row.get('content_size')) is not int or row['content_size'] < 0:
        raise ValueError('Missing registered size')
    return name


def admitted_local_inputs(plan):
    """Reuse byte-identical admitted forward inputs; never replay outputs."""
    evidence = Path('/Volumes/Data/test/recover-before-fuse')
    index_path = evidence/'receipts/rbf-final-refit-three-seed-all-row-full-independent-numeric-acceptance-20261004.json'
    assert sha(index_path) == plan['numeric_reference_admission_sha256']
    index = json.loads(index_path.read_text())
    entries = [r for r in index['seeds'] if r['seed'] == plan['seed']]
    assert len(entries) == 1
    entry = entries[0]
    assert entry['prediction_byte_proof_sha256'] == plan['forward_full_byte_and_coverage_admission_sha256']
    proof_path = Path(entry['prediction_byte_proof'])
    assert proof_path.is_relative_to(evidence) and sha(proof_path) == entry['prediction_byte_proof_sha256']
    proof = json.loads(proof_path.read_text())
    assert proof['all_registered_output_bytes_verified'] is True
    assert proof['all_46_train_sequences_row_coverage_verified'] is True
    assert proof['task_id'] == entry['forward_task_id'] and proof['rows'] == entry['rows'] == 225177
    assert len(proof['sequence_counts']) == 46 and sum(proof['sequence_counts'].values()) == proof['rows']
    sources = {}
    for rank, row in enumerate(plan['forward_outputs']):
        assert proof['artifacts'][row['key']] == row and row['task'] == proof['task_id']
        path = proof_path.parent/(row['key']+'.jsonl')
        assert path.stat().st_size == row['bytes'] and sha(path) == row['sha256']
        sources[f'forward-{rank}.jsonl'] = path
    event_path = evidence/f"artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed{plan['seed']}/events.json"
    assert event_path.stat().st_size == plan['events']['bytes'] and sha(event_path) == plan['events']['sha256']
    sources['events.json'] = event_path
    for path in (*sources.values(), index_path, proof_path):
        assert not any(p.is_symlink() for p in (path, *path.parents))
    proofs = [{'path': str(p), 'sha256': sha(p)} for p in (index_path, proof_path)]
    return sources, proofs


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--prefetched', type=Path, nargs='+')
    parser.add_argument('--reuse-admitted-inputs', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    assert output.is_relative_to(Path('/Volumes/Data/test/recover-before-fuse'))
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location('transport', here.parent / 'collect_terminal_reference.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    task = Task.get_task(task_id=TASK_ID)
    assert str(task.status) == 'completed', 'preserve nonterminal or failed task; do not collect as accepted'
    registered = {}
    for artifact in task.data.execution.artifacts:
        row = artifact.to_dict()
        name = validate_artifact(row, registered)
        registered[name] = {key: row[key] for key in ('uri', 'hash', 'content_size')}
    assert {'receipt', *(f'replay-rank{i}' for i in range(4))} <= registered.keys()
    submission = json.loads((here / 'full-submission.json').read_text())
    assert submission['task_id'] == TASK_ID
    plan = submission['plan']
    reused, prefetch_proofs = {}, []
    if args.prefetched is not None:
        for directory in args.prefetched:
            metadata = json.loads((directory / 'prefetch.json').read_text())
            collector = metadata.get('collector_name', 'prefetch_rank_outputs.py')
            assert collector in ('prefetch_rank_outputs.py', 'prefetch_selected_rank_outputs.py')
            sources, proof = validated_prefetch(
                directory, registered, sha(here / 'full-submission.json'), sha(here / collector))
            assert not reused.keys() & sources.keys(), 'overlapping prefetch sources forbidden'
            reused.update(sources)
            prefetch_proofs.append(proof)
    input_proofs = []
    if args.reuse_admitted_inputs:
        input_sources, input_proofs = admitted_local_inputs(plan)
        assert not reused.keys() & input_sources.keys()
        reused.update(input_sources)
    downloads = dict(registered)
    for name, item in [('events.json', plan['events']), *[(f'forward-{i}.jsonl', item) for i, item in enumerate(plan['forward_outputs'])]]:
        parent = Task.get_task(task_id=item['task'])
        artifact = parent.artifacts[item['key']]
        assert artifact.hash == item['sha256'] and artifact.size == item['bytes']
        assert name not in downloads
        downloads[name] = {'uri': artifact.url, 'hash': artifact.hash, 'content_size': artifact.size}
    assert shutil.disk_usage(output.parent).free > sum(row['content_size'] for name,row in downloads.items() if name not in reused) + 8 * 1024**3
    output.mkdir(exist_ok=False)
    (output / 'manifest.json').write_text(json.dumps(registered, indent=2) + '\n')
    receipt = {'task_id': TASK_ID, 'started_at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'downloads': {}, 'scientific_acceptance': False}
    receipt['prefetch_proofs'] = prefetch_proofs
    receipt['admitted_input_proofs'] = input_proofs
    receipt['collector_sha256'] = sha(Path(__file__))
    (output / 'download-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    session = Session()
    with requests.Session() as http:
        http.headers.update(session.add_auth_headers({}))
        for name, row in downloads.items():
            if name in reused:
                # Same external filesystem, no duplicate large allocation or
                # mutation of the independently byte-verified prefetch evidence.
                os.link(reused[name], output / name)
                assert sha(output / name) == row['hash']
                receipt['downloads'][name] = {'bytes': row['content_size'], 'sha256': row['hash'],
                                              'prefetched_original': str(reused[name])}
                (output / 'download-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
                continue
            assert urlparse(row['uri']).hostname in ('10.100.34.118', 'minio.zhht.ai.com')
            receipt['downloads'][name] = module.download(http, row['uri'], output / name, row['hash'], row['content_size'])
            (output / 'download-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    task.reload()
    assert str(task.status) == 'completed'
    current = {a.key: {k: a.to_dict()[k] for k in ('uri', 'hash', 'content_size')} for a in task.data.execution.artifacts}
    assert current == registered, 'artifact registration changed during readback'
    for proof in prefetch_proofs + input_proofs:
        assert sha(Path(proof['path'])) == proof['sha256']
    receipt['full_byte_readback_complete'] = True
    (output / 'download-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'output': str(output), 'full_byte_readback_complete': True, 'numeric_verification_pending': True}))


if __name__ == '__main__':
    main()
