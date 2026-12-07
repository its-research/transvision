"""Linux synthetic controls only; never imports SDK or opens real evidence.

Unexecuted candidate. Retain all control fixtures and failure evidence.
"""
import copy
import importlib.util
import io
import json
from pathlib import Path
import platform
import sys
import tarfile


def check(condition, message):
    if not condition:
        raise ValueError(message)


def build(module, root, proof_change=None, result_change=None, extra_member=None, omit_member=None):
    root.mkdir()
    proof = dict(complete46_six_scope_numeric_coverage=True, sequence_count=46,
                 totals=dict(events=7445, labels=5560061, factors=223355),
                 semantic_ATOL_RTOL=[1e-8, 1e-8], factor_ATOL_RTOL=[1e-4, 1e-4],
                 full_teacher_scientific_acceptance=False, priority_training_admitted=False)
    if proof_change:
        proof.update(proof_change)
    def raw(obj):
        return json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    payload = {
        module.JOIN_MEMBER: raw(proof),
        'targets/terminal-remaining45-collection.json': b'{"synthetic":true}',
        'targets/source-aware46-index.json': b'{"synthetic":true}',
        'targets/execution-binding.json': b'{"synthetic":true}',
        'targets/full46-source-bound-join/complete46-source-bound-numeric-join.json': b'{"synthetic":true}',
        'runtime/collector.stdout': b'synthetic collector exit0\n',
        'runtime/collector.stderr': b'',
        'runtime/sixscope.stdout': b'synthetic join exit0\n',
        'runtime/sixscope.stderr': b'',
    }
    if omit_member:
        payload.pop(omit_member)
    records = {}
    with tarfile.open(root/module.ARCHIVE, 'w:gz') as archive:
        for name, content in payload.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(content)
            archive.addfile(entry, io.BytesIO(content))
            records[name] = dict(bytes=len(content), sha256=module.hashlib.sha256(content).hexdigest())
        if extra_member:
            entry = tarfile.TarInfo(extra_member)
            entry.size = 1
            archive.addfile(entry, io.BytesIO(b'x'))
    archive_spec = module.fingerprint(root/module.ARCHIVE)
    index = dict(archive_bytes=archive_spec['bytes'], archive_sha256=archive_spec['sha256'],
                 members=records, all_member_SHA_readback_passed=True, original_directories_retained=True)
    result = dict(source_task=module.SOURCE, collection_task='synthetic-collection',
                  automatic_retry=False, teacher_task_modified=False, numerical_oracles_reexecuted=False,
                  complete46_six_scope_numeric_coverage=True, original_sources_unchanged=True,
                  full_teacher_scientific_acceptance=False, priority_training_admitted=False,
                  full_A_K_complete=False, sixscope_report_sha256=module.hashlib.sha256(raw(proof)).hexdigest())
    if result_change:
        result.update(result_change)
    bodies = {'result.json': raw(result), module.INDEX: raw(index), module.JOIN: raw(proof),
              'resources.json': b'{"synthetic":true}',
              'terminal-remaining45-collection.json': b'{"synthetic":true}',
              'collector.stdout': b'synthetic collector exit0\n', 'collector.stderr': b'',
              'sixscope.stdout': b'synthetic join exit0\n', 'sixscope.stderr': b''}
    for name, content in bodies.items():
        (root/name).write_bytes(content)
    names = tuple(bodies) + (module.ARCHIVE,)
    return dict(task_id='synthetic-collection', status='completed', entry_sha256='synthetic-entry',
                source_task=module.SOURCE, artifacts={name: module.fingerprint(root/name) for name in names})


def main():
    check(platform.system() == 'Linux' and not sys.flags.optimize, 'Linux controls only')
    check(len(sys.argv) == 2, 'one fresh synthetic output directory')
    output = Path(sys.argv[1])
    check(not output.exists(), 'preserve old fixtures')
    output.mkdir()
    spec = importlib.util.spec_from_file_location('saved_verifier', Path(__file__).with_name('verify_saved_collection.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    accepted = []
    rejected = []
    def run(root, registration):
        return module.verify(root, registration, 'synthetic-collection', 'synthetic-entry')
    good = output/'positive'
    registration = build(module, good)
    result = run(good, registration)
    check(result['all_archived_member_SHA_passed'] is True and result['full_A_K_complete'] is False, 'positive scope')
    accepted.append('complete synthetic archive and original summary boundaries')
    check(result['all_standalone_archived_duplicate_outputs_identical'] is True,
          'all six duplicate outputs independently bound')
    def reject(label, root, registration):
        try:
            run(root, registration)
        except (ValueError, KeyError, FileNotFoundError):
            rejected.append(label)
        else:
            raise ValueError('accepted tamper: '+label)
    for field, bad in [('task_id', 'other'), ('status', 'in_progress'), ('entry_sha256', 'other'), ('source_task', 'other')]:
        changed = copy.deepcopy(registration)
        changed[field] = bad
        reject('registration '+field, good, changed)
    for flag in ('automatic_retry', 'teacher_task_modified', 'numerical_oracles_reexecuted',
                 'full_teacher_scientific_acceptance', 'priority_training_admitted', 'full_A_K_complete'):
        root = output/('claim-'+flag)
        reject('claim '+flag, root, build(module, root, result_change={flag: True}))
    for flag in ('complete46_six_scope_numeric_coverage', 'original_sources_unchanged'):
        root = output/('missing-'+flag)
        reject('missing '+flag, root, build(module, root, result_change={flag: False}))
    cases = [
        ('cohort count', {'sequence_count': 45}),
        ('forest factor count mixed into teacher', {'totals': dict(events=7445, labels=5560061, factors=225177)}),
        ('semantic threshold', {'semantic_ATOL_RTOL': [1e-7, 1e-7]}),
        ('factor threshold', {'factor_ATOL_RTOL': [1e-3, 1e-3]}),
        ('priority claim', {'priority_training_admitted': True}),
    ]
    for i, (label, change) in enumerate(cases):
        root = output/('summary-'+str(i))
        reject(label, root, build(module, root, proof_change=change))
    root = output/'undeclared-member'
    reject('undeclared member', root, build(module, root, extra_member='extra'))
    root = output/'missing-target-binding'
    reject('missing target binding', root, build(module, root, omit_member='targets/execution-binding.json'))
    root = output/'changed-saved-log'
    changed = build(module, root)
    (root/'collector.stdout').write_bytes(b'tampered')
    reject('saved bytes changed', root, changed)
    for i, name in enumerate(module.DUPLICATE_MEMBERS):
        root = output/('reregistered-duplicate-'+str(i))
        changed = build(module, root)
        (root/name).write_bytes(b'registered different execution output')
        changed['artifacts'][name] = module.fingerprint(root/name)
        reject('registered but archive mismatch '+name, root, changed)
    for i, member_name in enumerate(module.DUPLICATE_MEMBERS.values()):
        root = output/('missing-duplicate-'+str(i))
        changed = build(module, root, omit_member=member_name)
        reject('missing duplicate member '+member_name, root, changed)
    root = output/'symlink-log'
    changed = build(module, root)
    # This creates a new owned fixture only. No real evidence is deleted.
    (root/'collector.stdout').rename(root/'owned-log')
    (root/'collector.stdout').symlink_to(root/'owned-log')
    reject('saved symlink', root, changed)
    for i, bad in enumerate(('', '.', '..', '/absolute', '../escape', 'a//b', 'a/./b', 'a\\b')):
        try:
            module.name_ok(bad)
        except ValueError:
            rejected.append('member path '+str(i))
        else:
            raise ValueError('accepted unsafe name')
    receipt = dict(accepted=accepted, rejected=rejected, synthetic_only=True,
                   real_collection_executed=False, real_artifact_read=False,
                   numerical_oracles_executed=False, actual_A100_runtime_qualified=False)
    with (output/'software-controls.json').open('x') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(accepted=len(accepted), rejected=len(rejected), synthetic_only=True)))


if __name__ == '__main__':
    main()
