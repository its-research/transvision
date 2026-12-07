"""Linux read-only registration binding before and after artifact transport.

Candidate only. No Task creation/edit, artifact download, model/event computation,
source deletion, or automatic retry. Does not itself prove saved-byte integrity.
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys


def need(ok, message):
    if not ok:
        raise ValueError(message)


def identities(task):
    rows = {}
    for name, artifact in task.artifacts.items():
        size = artifact.size
        sha = artifact.hash
        need(type(size) is int and size >= 0, 'registered exact length')
        need(type(sha) is str and len(sha) == 64 and all(c in '0123456789abcdef' for c in sha), 'registered SHA256')
        need(type(artifact.url) is str and artifact.url.startswith('http://10.100.34.118:8081/'), 'original files origin')
        rows[name] = dict(bytes=size, sha256=sha, url=artifact.url)
    return rows


def capture(task, source, publication, wrapper, expected_entry, expected_publication):
    for item in (task, source, publication):
        item.reload()
        need(str(item.status) == 'completed', 'completed producer, publication and collection')
    need(source.id == wrapper.SOURCE and publication.id == expected_publication, 'original source and fixed publication')
    source_sha = hashlib.sha256(source.data.script.diff.encode()).hexdigest()
    entry_sha = hashlib.sha256(task.data.script.diff.encode()).hexdigest()
    need(source_sha == wrapper.PINS['target_script'], 'original teacher script')
    need(entry_sha == expected_entry, 'exact registered collector entry')
    params = task.get_parameters()
    plan = json.loads(params['General/collection'])
    wrapper.validate_plan(plan)
    need(plan['entry_sha256'] == expected_entry and plan['publication_task'] == expected_publication, 'exact collection plan')
    container = task.data.to_dict()['container']
    source_container = source.data.to_dict()['container']
    need(container['image'] == source_container['image'] and wrapper.IMAGE in container['image'], 'original frozen image')
    published = identities(publication)
    package = published['original-terminal-and-sixscope-sources']
    need(package['bytes'] == wrapper.PACKAGE_BYTES and package['sha256'] == wrapper.PACKAGE_SHA, 'registered exact source package')
    outputs = identities(task)
    required = {'result.json', 'resources.json', 'complete-final-collection-evidence.tar.gz',
                'complete-final-collection-evidence-index.json', 'terminal-remaining45-collection.json',
                'source-aware-six-scope-optimized-target-full46-join-v2.json',
                'collector.stdout', 'collector.stderr', 'sixscope.stdout', 'sixscope.stderr'}
    need(required <= set(outputs), 'all final outputs registered')
    # Capture every source artifact, not just the numerical summaries.
    return dict(task_id=task.id, status=str(task.status), entry_sha256=entry_sha,
                source_task=source.id, source_status=str(source.status), source_entry_sha256=source_sha,
                publication_task=publication.id, publication_status=str(publication.status),
                plan=plan, container=container, artifacts=outputs,
                source_artifacts=identities(source), source_package=package)


def main():
    need(platform.system() == 'Linux' and not sys.flags.optimize, 'Linux only; no Mac hashing')
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=True)
    parser.add_argument('--entry-sha256', required=True)
    parser.add_argument('--publication-task', required=True)
    parser.add_argument('--before', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    need(len(args.entry_sha256) == 64 and all(c in '0123456789abcdef' for c in args.entry_sha256), 'explicit entry SHA256')
    spec = importlib.util.spec_from_file_location('frozen_collection_wrapper', Path(__file__).with_name('task_entry.py'))
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    from clearml import Task
    task = Task.get_task(task_id=args.task)
    source = Task.get_task(task_id=wrapper.SOURCE)
    publication = Task.get_task(task_id=args.publication_task)
    initial = capture(task, source, publication, wrapper, args.entry_sha256, args.publication_task)
    # Independent reload catches changes during the capture itself.
    final = capture(task, source, publication, wrapper, args.entry_sha256, args.publication_task)
    need(initial == final, 'registration changed during read')
    if args.before is not None:
        need(args.before.is_file() and not any(p.is_symlink() for p in (args.before, *args.before.parents)), 'ordinary previous snapshot')
        before = json.loads(args.before.read_bytes())
        prior = before['binding']
        need(prior == final, 'registration changed across transport; no automatic retry')
    receipt = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(), binding=final,
                   registration_stable_during_read=True,
                   registration_stable_across_transport=args.before is not None,
                   saved_byte_SHA_verified=False, scientific_acceptance=False,
                   no_task_mutation=True, automatic_retry=False)
    with args.output.open('x') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(task=task.id, artifacts=len(final['artifacts']),
                          stable_across_transport=args.before is not None,
                          saved_byte_SHA_verified=False)))


if __name__ == '__main__':
    main()
