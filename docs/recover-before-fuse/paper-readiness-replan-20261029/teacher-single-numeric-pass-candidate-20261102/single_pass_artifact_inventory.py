"""Map original supervised output files to explicit logical artifact names.

Linux publication preparation only. No upload, copies, report edits, Task action
or claim that a whole Task completed. Independent collectors recheck all bytes.
"""
import hashlib
import json
import sys
from pathlib import Path

DRIVER = '5adf8183ae88d825f8ddd227c40d6d7d9d87ab46fc300872328811b08d772103'
SUPERVISOR = '6dd763ec75119df1544a9f9f85238258d03dafcfb5224a3aeedd2f3376973eca'
OUTPUTS = ('single-pass-independent-targets.json', 'execution.json',
           'single-pass-evidence/candidate-report.json',
           'single-pass-evidence/candidate-requests.bin',
           'single-pass-evidence/candidate-results.bin',
           'single-pass-evidence/single-pass-protocol.json')
SUPERVISED = ('child-start.json', 'process.json', 'child.log')
MAX_FILE = 32 * 1024**2
MAX_TOTAL = 128 * 1024**2


def pin(path):
    path = Path(path).absolute()
    assert path.is_file() and not any(p.is_symlink() for p in (path, *path.parents))
    before = path.stat()
    assert 0 <= before.st_size <= MAX_FILE
    h = hashlib.sha256()
    count = 0
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024**2), b''):
            count += len(block)
            h.update(block)
    after = path.stat()
    fields = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    assert fields(before) == fields(after) and count == after.st_size
    return dict(source_path=str(path), bytes=count, sha256=h.hexdigest())


def build(attempt, admission, closure, sequence, *, admission_sha256, closure_sha256):
    assert sys.platform == 'linux' and not sys.flags.optimize
    assert type(sequence) is str and len(sequence) == 4 and sequence.isascii() and sequence.isdigit()
    attempt = Path(attempt).absolute()
    assert attempt.is_dir() and not any(p.is_symlink() for p in (attempt, *attempt.parents))
    paths = {name:attempt/'sequence-output'/name for name in OUTPUTS}
    paths.update({name:attempt/name for name in SUPERVISED})
    paths.update({'resource-admission.json':Path(admission), 'source-lock.json':Path(closure)})
    assert len(paths) == 11 and len({str(p.absolute()) for p in paths.values()}) == 11
    files = {name:pin(path) for name, path in paths.items()}
    assert sum(item['bytes'] for item in files.values()) <= MAX_TOTAL
    assert files['resource-admission.json']['sha256'] == admission_sha256
    assert files['source-lock.json']['sha256'] == closure_sha256
    read = lambda name: json.loads(paths[name].read_bytes())
    start, process, execution, report = (read(name) for name in (
        'child-start.json', 'process.json', 'execution.json', 'single-pass-independent-targets.json'))
    assert start['sequence_id'] == process['sequence_id'] == execution['sequence'] == report['sequence_id'] == sequence
    assert type(start['pid']) is int and start['pid'] > 0 and process['pid'] == start['pid']
    for value in (start, process):
        assert value['actual_driver_SHA256'] == DRIVER and value['supervisor_SHA256'] == SUPERVISOR
        assert value['automatic_retry'] is False
    assert process['process_terminal_observed'] is True
    assert type(process['exit_code']) is int and process['exit_code'] == 0
    assert process['supervisor_observation_failure'] is None
    assert process['driver_source_SHA_rechecked'] is True
    assert process['child_output_directory'] == str(attempt/'sequence-output')
    assert execution['failure'] is None and execution['automatic_retry'] is False
    assert report['kind'] == 'mixed_teacher_single_pass_independent_targets_v1'
    assert report['actual_single_pass_driver_SHA256'] == DRIVER
    assert report['resource_admission_SHA256'] == admission_sha256
    assert report['single_pass_source_closure_SHA256'] == closure_sha256
    for item in files.values():
        assert pin(item['source_path']) == item
    rows = [dict(path=name, artifact_key='single-pass-'+sequence+'-'+name.replace('/', '--'), **item)
            for name, item in sorted(files.items())]
    assert len({item['artifact_key'] for item in rows}) == 11
    return dict(kind='teacher_single_pass_original_file_publication_inventory_v1', sequence_id=sequence,
                files=rows, original_files_copied_or_rewritten=False, upload_performed=False,
                whole_Task_terminal_claimed=False, independent_process_and_transport_reader_still_required=True,
                full_teacher_scientific_acceptance=False, priority_training_admitted=False)
