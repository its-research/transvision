"""Bind a completed collection to the frozen streamed CPU reader.

Creates a job description only. Linux runtime, shared resources and all input
restoration still require admission before this job may run.
"""
import argparse
import json
from pathlib import Path

from bind_semantic_database import digest
from inspect_terminal_storage import TASK_ID
from streamed_CPU_pipeline import SUBMISSION_SHA

HERE = Path(__file__).resolve().parent
EVIDENCE = Path('/Volumes/Data/test/recover-before-fuse')


def build(collection, member_index, input_preparation, sources):
    collection, member_index = Path(collection).absolute(), Path(member_index).absolute()
    input_preparation, sources = Path(input_preparation).absolute(), Path(sources).absolute()
    for path in (collection, member_index, input_preparation, sources):
        assert not any(p.is_symlink() for p in (path, *path.parents))
    assert collection.is_relative_to(EVIDENCE)
    assert digest(HERE/'full-submission.json') == SUBMISSION_SHA
    submission = json.loads((HERE/'full-submission.json').read_text())
    plan = submission['plan']
    download = json.loads((collection/'download-receipt.json').read_text())
    registered = json.loads((collection/'manifest.json').read_text())
    receipt = json.loads((collection/'receipt').read_text())
    index = json.loads(member_index.read_text())
    assert submission['task_id'] == download['task_id'] == index['task_id'] == TASK_ID
    assert download['full_byte_readback_complete'] is True
    assert receipt['plan'] == plan and receipt['failure'] is None
    assert receipt['all_46_sequences_7445_events_completed'] is True
    assert digest(collection/'receipt') == registered['receipt']['hash']
    assert all(digest(Path(path)) == sha for path, sha in index['input_snapshots'].items())
    assert set(index['input_snapshots']) == {
        str(collection/name) for name in ('manifest.json', 'download-receipt.json', 'receipt', 'events.json')}
    assert {r['rank'] for r in index['ranks']} == set(range(4))
    for rank in index['ranks']:
        row = registered[f"replay-rank{rank['rank']}"]
        assert rank['all_member_bytes_verified'] is True
        assert row['hash'] == rank['archive_sha256']
        assert row['content_size'] == rank['archive_bytes']
        assert digest(collection/f"replay-rank{rank['rank']}") == row['hash']
    package = json.loads((sources/'manifest.json').read_text())
    assert digest(sources/'sources.tar.gz') == package['archive_sha256']
    source_files = {r['original_path']: r['sha256'] for r in package['files']}
    assert len(source_files) == len(package['files'])
    assert all(digest(Path(path)) == sha for path, sha in source_files.items())
    assert str(HERE/'streamed_CPU_pipeline.py') in source_files
    preparation = json.loads((input_preparation/'preparation.json').read_text())
    members_path = input_preparation/'input-members.json'
    assert digest(members_path) == preparation['input_manifest_sha256']
    inputs = json.loads(members_path.read_text())['files']
    assert len(inputs) == preparation['raw_cache_members'] + preparation['sidecar_members']
    assert sum(r['bytes'] for r in inputs) == preparation['raw_cache_restored_bytes'] + preparation['sidecar_raw_bytes']
    paths = {}
    for key in ('events', 'checkpoint'):
        candidates = [r for r in inputs if r['sha256'] == plan[key]['sha256'] and r['bytes'] == plan[key]['bytes']]
        assert len(candidates) == 1
        paths[key] = candidates[0]['original_path']
    forward_paths = []
    for rank, row in enumerate(plan['forward_outputs']):
        path = collection/f'forward-{rank}.jsonl'
        assert path.stat().st_size == row['bytes'] and digest(path) == row['sha256']
        forward_paths.append(str(EVIDENCE/'full46-streamed-CPU-forward-inputs'/path.name))
    job = dict(task_id=TASK_ID, producer_status='completed', plan=plan, receipt=receipt,
               registered_artifacts=registered, member_index=index, source_files=source_files,
               events_path=paths['events'], checkpoint_path=paths['checkpoint'], forward_paths=forward_paths)
    scratch = sum(max(d['bytes'] for d in r['databases'].values()) for r in index['ranks'])
    controls = dict(
        completed_collection_sha256=digest(collection/'download-receipt.json'),
        member_index_sha256=digest(member_index), source_manifest_sha256=digest(sources/'manifest.json'),
        input_manifest_sha256=digest(members_path), input_preparation_sha256=digest(input_preparation/'preparation.json'),
        four_process_database_scratch_bytes=scratch,
        restored_inputs_bytes=sum(r['bytes'] for r in inputs),
        forward_input_bytes=sum(r['bytes'] for r in plan['forward_outputs']),
        source_bytes=package['bytes'],
        disk_formula_excludes_runtime_reports_filesystem_reserve_and_live_teacher=True,
        CPU_or_memory_hard_caps_added=False, remote_CPU_admitted=False,
        task_submitted=False, scientific_acceptance=False)
    return dict(job=job, preparation=controls)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('collection', type=Path)
    parser.add_argument('member_index', type=Path)
    parser.add_argument('input_preparation', type=Path)
    parser.add_argument('sources', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    value = build(args.collection, args.member_index, args.input_preparation, args.sources)
    with args.output.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
    print(json.dumps(value['preparation']))
