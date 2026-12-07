"""Linux-only saved artifact verifier. No model or event recomputation.

Candidate only: not qualified until software controls and source binding pass.
The registration snapshot must be obtained independently from current ClearML.
No SDK, network, extraction, deletion, task mutation, or retry occurs here.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path, PurePosixPath
import sys
import tarfile

SOURCE = '18abed2123c14d63ac411ec7ea6ba611'
ARCHIVE = 'complete-final-collection-evidence.tar.gz'
INDEX = 'complete-final-collection-evidence-index.json'
JOIN = 'source-aware-six-scope-optimized-target-full46-join-v2.json'
JOIN_MEMBER = 'sixscope/' + JOIN
DUPLICATE_MEMBERS = {
    JOIN: JOIN_MEMBER,
    'terminal-remaining45-collection.json': 'targets/terminal-remaining45-collection.json',
    'collector.stdout': 'runtime/collector.stdout',
    'collector.stderr': 'runtime/collector.stderr',
    'sixscope.stdout': 'runtime/sixscope.stdout',
    'sixscope.stderr': 'runtime/sixscope.stderr',
}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(path):
    digest = hashlib.sha256()
    count = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            count += len(block)
            digest.update(block)
    return dict(bytes=count, sha256=digest.hexdigest())


def ordinary(path):
    need(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)), 'ordinary saved file')


def name_ok(name):
    need(type(name) is str and name not in ('', '.', '..'), 'explicit member')
    path = PurePosixPath(name)
    need(not path.is_absolute() and '..' not in path.parts and str(path) == name and '\\' not in name, 'relative member')


def verify(root, registration, expected_task, expected_entry):
    need(registration['task_id'] == expected_task and registration['status'] == 'completed', 'collection terminal identity')
    need(registration['entry_sha256'] == expected_entry, 'independent registered entry identity')
    need(registration['source_task'] == SOURCE, 'original teacher source')
    names = ('result.json', INDEX, ARCHIVE, JOIN, 'resources.json',
             'terminal-remaining45-collection.json', 'collector.stdout',
             'collector.stderr', 'sixscope.stdout', 'sixscope.stderr')
    registered = registration['artifacts']
    need(set(names) <= set(registered), 'all mandatory final artifacts registered')
    for name in names:
        path = root/name
        ordinary(path)
        need(fingerprint(path) == {k: registered[name][k] for k in ('bytes', 'sha256')}, 'full registered saved artifact: '+name)
    result = json.loads((root/'result.json').read_bytes())
    need(result['source_task'] == SOURCE and result['collection_task'] == expected_task, 'result source binding')
    for flag in ('complete46_six_scope_numeric_coverage', 'original_sources_unchanged'):
        need(result[flag] is True, 'required completion: '+flag)
    for flag in ('automatic_retry', 'teacher_task_modified', 'numerical_oracles_reexecuted',
                 'full_teacher_scientific_acceptance', 'priority_training_admitted', 'full_A_K_complete'):
        need(result[flag] is False, 'original claim boundary: '+flag)
    need('error_type' not in result and 'preservation_error_type' not in result, 'no hidden collection error')
    index = json.loads((root/INDEX).read_bytes())
    need(index['all_member_SHA_readback_passed'] is True and index['original_directories_retained'] is True, 'preservation proof')
    need(fingerprint(root/ARCHIVE) == dict(bytes=index['archive_bytes'], sha256=index['archive_sha256']), 'archive index binding')
    records = index['members']
    required = {JOIN_MEMBER, 'targets/terminal-remaining45-collection.json',
                'targets/source-aware46-index.json', 'targets/execution-binding.json',
                'targets/full46-source-bound-join/complete46-source-bound-numeric-join.json'}
    need(required <= set(records), 'complete original source-aware joins')
    need(set(DUPLICATE_MEMBERS.values()) <= set(records), 'all duplicate output members present')
    for standalone, member_name in DUPLICATE_MEMBERS.items():
        need(records[member_name] == fingerprint(root/standalone),
             'standalone and archived output binding: '+standalone)
    seen = set()
    join_bytes = None
    with tarfile.open(root/ARCHIVE, 'r|gz') as archive:
        for member in archive:
            name_ok(member.name)
            need(member.isfile() and member.name in records and member.name not in seen, 'unique regular declared member')
            spec = records[member.name]
            need(type(spec['bytes']) is int and 0 <= spec['bytes'] == member.size, 'member size')
            digest = hashlib.sha256()
            count = 0
            saved = bytearray() if member.name == JOIN_MEMBER else None
            if saved is not None:
                need(member.size <= 64 * 1024**2, 'bounded summary')
            with archive.extractfile(member) as source:
                for block in iter(lambda: source.read(4 * 1024**2), b''):
                    count += len(block)
                    digest.update(block)
                    if saved is not None:
                        saved.extend(block)
            need(dict(bytes=count, sha256=digest.hexdigest()) == spec, 'complete member SHA')
            if saved is not None:
                join_bytes = bytes(saved)
            seen.add(member.name)
    need(seen == set(records), 'no missing members')
    need(join_bytes == (root/JOIN).read_bytes(), 'standalone and archived join bytes identical')
    need(hashlib.sha256(join_bytes).hexdigest() == result['sixscope_report_sha256'], 'result join binding')
    proof = json.loads(join_bytes)
    need(proof['complete46_six_scope_numeric_coverage'] is True and proof['sequence_count'] == 46, '46 original scopes')
    need(proof['totals'] == dict(events=7445, labels=5560061, factors=223355), 'teacher cohort totals')
    need(proof['semantic_ATOL_RTOL'] == [1e-8, 1e-8] and proof['factor_ATOL_RTOL'] == [1e-4, 1e-4], 'original tolerances')
    need(proof['full_teacher_scientific_acceptance'] is False and proof['priority_training_admitted'] is False, 'retain original downstream gates')
    return dict(source_task=SOURCE, collection_task=expected_task,
                saved_registered_artifact_SHA_passed=True, archived_member_count=len(seen),
                all_archived_member_SHA_passed=True, standalone_archived_join_identical=True,
                all_standalone_archived_duplicate_outputs_identical=True,
                complete46_six_scope_numeric_coverage=True,
                full_teacher_scientific_acceptance=False, priority_training_admitted=False,
                formal_resource_comparison=False, full_A_K_complete=False,
                note='Saved artifact integrity and original join checks; not a new numerical oracle.')


def main():
    need(platform.system() == 'Linux' and not sys.flags.optimize, 'Linux only; no Mac computation')
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--task', required=True)
    parser.add_argument('--entry-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    ordinary(args.registration)
    registration = json.loads(args.registration.read_bytes())
    need(registration['registration_stable_during_read'] is True and
         registration['registration_stable_across_transport'] is True,
         'final before/after registration binding required')
    result = verify(args.root, registration['binding'], args.task, args.entry_sha256)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
