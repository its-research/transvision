"""Collect original 0010 six-check bytes plus its completed factor repair.

The original failed container, report headers and retained scratch remain
unchanged. This writes a separately named composite receipt, never a forged
successful original numeric terminal. Execute on Linux after index24/source7.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
OLD = Path('/home/lbin/rbf-original1337-retry0010-jumps-once-20261029')
REPAIR = Path('/home/lbin/rbf-original1337-0010-factor-origin-repair-once-20261101')
FROZEN = Path('/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253/namespace')
POST = Path('/home/lbin/rbf-approved0094-Linux-collection-preparation-20261106/postcheck_original_rank6_completed.py')
CONDITION = Path('/home/lbin/rbf-0010-source7-composite-condition-candidate-20261101/composite_condition.py')
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def module(name, path, pin):
    assert sha(path) == pin
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.absolute()
    assert output == ROOT / '0010-composite-collection-container-output/collection-once'
    assert not any(p.is_symlink() for p in (output, *output.parents))
    assert shutil.disk_usage(output.parent).free > 8 * 1024**3 + 32 * 1024**2
    receiver = module('source_receiver', ROOT / 'verify_original7_once.py',
                      'cbc312577f6245c707e0c0ddeee7b6e08d1b3e7cafb0ed51ee7698b94baf5afc')
    predecessor = receiver.prior24()
    source_path = ROOT / 'source7-0010-once/complete-source-seven.json'
    client_path = ROOT / '0010-source-client-terminal.json'
    prep_path = ROOT / '0010-original7-source-preparation.json'
    source = load(source_path)
    client = load(client_path)
    assert sha(prep_path) == receiver.PREP_SHA
    expected = load(prep_path)['original_files']
    assert source['sequence'] == client['sequence'] == '0010'
    assert source['all7_full_source_SHA_passed_on112'] is True and source['exact_EOF'] is True
    assert source['files'] == [{k: row[k] for k in ('path', 'bytes', 'sha256')} for row in expected]
    assert source['receiver_SHA256'] == sha(ROOT / 'verify_original7_once.py')
    assert type(client['actual_client_exit_code']) is int and client['actual_client_exit_code'] == 0
    assert client['source_before_metadata'] == client['source_after_metadata']
    assert len(client['source_before_metadata']) == 7 and client['source_metadata_stable'] is True
    assert client['send_error'] is None and client['metadata_error'] is None
    assert client['Mac_SHA_or_numeric_computation'] is False
    for row, meta in zip(expected, client['source_before_metadata']):
        assert meta['logical_path'] == row['path'] and meta['bytes'] == row['bytes']
    condition_module = module('original_composite_condition', CONDITION, receiver.CONDITION_SHA)
    condition = condition_module.prove()
    assert condition == source['composite_condition']
    inventory = module('original_inventory_helpers', ROOT / 'collect0010_parser_terminal_inventory_remote.py',
                       '0d813596299852ab751fc853706b7ffc9ca5dcb42661fde5fe5ce4ff667dafba')
    reader = module('original_parser_report_reader', ROOT / 'check0010_parser_terminal_reports_remote.py',
                    '0404b59ea6602724d4ebbc7c09b18fe4c1ea9c79c3645a268d23adc9e6ef0a51')
    protocol = module('frozen_source_parser_protocol', ROOT / 'scoped_parse_source_reader.py',
                      'dfb90669ea63e6040679203c93326ae9938843072cf601eac4c5c6232aa7637b')
    common = module('original_postconditions', POST,
                    '61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc')
    common.B = FROZEN
    contract_path = OLD / 'sequence0010-payload-cache-retry-contract.json'
    assert sha(contract_path) == inventory.CONTRACT
    assert sha(OLD / 'source-stage-manifest.json') == inventory.MANIFEST
    for row in load(OLD / 'source-stage-manifest.json')['files']:
        assert inventory.pin(inventory.member_path(OLD, row['name'])) == {k: row[k] for k in ('bytes', 'sha256')}
    c = load(contract_path)
    v = OLD / 'output/verification'
    report = load(v / 'sequence-numeric-result.json')
    storage = load(v / 'independent-storage.json')
    factor_path = REPAIR / 'output/verification/original-factors.json'
    factor = load(factor_path)
    optimization = load(v / 'structural-parse-optimization.json')
    postconditions = reader.verify_numeric_records(report['numeric'], report, storage, factor,
                                                   optimization, c, common.original_postconditions, common.COMMON)
    sealed = load(OLD / 'real-sealed-storage.json')
    gzip_path = Path('/home/lbin/rbf-teacher-rank6-compact-20261015/collected/rank-6/0010/sequence-0.compact.sqlite.gz')
    assert inventory.pin(gzip_path) == dict(bytes=sealed['stored_bytes'], sha256=sealed['stored_sha256'])
    from clearml import Task
    task = Task.get_task(task_id=c['task_id'])
    task.reload()
    artifact = task.artifacts['replay-rank6']
    assert artifact.size == c['archive_bytes'] and artifact.hash == c['archive_sha256']
    output.mkdir(exist_ok=False)
    readback = output / 'readback'
    readback.mkdir()
    pins = {}
    def copy_file(source_file, relative):
        spec = inventory.pin(source_file)
        assert spec['bytes'] <= 2 * 1024**2
        assert not Path(relative).is_absolute() and '..' not in Path(relative).parts
        target = readback / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        data = source_file.read_bytes()
        assert hashlib.sha256(data).hexdigest() == spec['sha256']
        with target.open('xb') as stream:
            stream.write(data)
        assert inventory.pin(target) == spec
        pins[relative] = spec
    retained = []
    old_pins = {}
    for path in sorted(OLD.rglob('*')):
        assert not path.is_symlink()
        if not path.is_file():
            continue
        relative = path.relative_to(OLD).as_posix()
        if path.stat().st_size > 2 * 1024**2:
            pin = inventory.pin(path)
            assert relative.startswith('output/verification/rbf-one-database-') and relative.endswith('/state.sqlite')
            retained.append(dict(path=str(path), relative=relative, **pin))
            continue
        assert relative not in ('output/verification/original-factors.json', 'output/verification/terminal.json', 'output/verification/composite-terminal.json')
        copy_file(path, relative)
        old_pins[relative] = pins[relative]
    assert len(retained) == 1 and retained[0]['bytes'] == 1039708160
    # The unchanged source reader's only mapping is its permitted readback root.
    protocol.BASE = output
    parser_evidence = protocol.read_collected_source(readback, old_pins)
    for path in sorted(REPAIR.rglob('*')):
        assert not path.is_symlink()
        if path.is_file():
            copy_file(path, 'repair-attempt/' + path.relative_to(REPAIR).as_posix())
    copy_file(factor_path, 'output/verification/original-factors.json')
    for path, name in [(source_path, 'complete-source-seven.json'), (client_path, 'actual-client-terminal.json'),
                       (prep_path, 'original7-source-preparation.json')]:
        copy_file(path, 'provenance/' + name)
    for cid, name, expected_exit in [(condition['original_failed_container'], 'original', 1),
                                      (condition['repair_container'], 'repair', 0)]:
        observed = json.loads(subprocess.check_output(['docker', 'inspect', cid]))[0]
        assert observed['Id'] == cid and observed['Image'] == IMAGE and observed['RestartCount'] == 0
        assert observed['State']['Status'] == 'exited' and observed['State']['ExitCode'] == expected_exit
        record = {k: observed[k] for k in ('Id', 'Name', 'Image', 'Args', 'State', 'RestartCount')}
        record_path = readback / ('provenance/' + name + '-container.json')
        write(record_path, record)
        pins[record_path.relative_to(readback).as_posix()] = inventory.pin(record_path)
        logs = subprocess.run(['docker', 'logs', cid], capture_output=True)
        assert logs.returncode == 0
        for label, raw in [('stdout', logs.stdout), ('stderr', logs.stderr)]:
            assert len(raw) <= 2 * 1024**2
            relative = 'provenance/' + name + '.' + label + '.log'
            with (readback / relative).open('xb') as stream:
                stream.write(raw)
            pins[relative] = inventory.pin(readback / relative)
    terminal = dict(kind='0010_explicit_two_component_terminal_v1',
                    status='composite_six_and_factor_checked', contract_sha256=sha(contract_path),
                    numeric_result_sha256=sha(v / 'sequence-numeric-result.json'),
                    independent_storage_sha256=sha(v / 'independent-storage.json'),
                    factor_result_sha256=sha(factor_path), original_failure_sha256=sha(v / 'failure.json'),
                    original_numeric_container=condition['original_failed_container'], original_numeric_exit_code=1,
                    factor_repair_container=condition['repair_container'], factor_repair_exit_code=0,
                    six_and_factor_components_passed=True, original_failed_attempt_preserved=True,
                    same_single_numeric_attempt=False, original_failed_scratch_preserved=True,
                    original_scratch_released=False, retained_original_failed_scratch=retained,
                    six_oracles_reexecuted=False)
    terminal_path = readback / 'output/verification/composite-terminal.json'
    write(terminal_path, terminal)
    pins[terminal_path.relative_to(readback).as_posix()] = inventory.pin(terminal_path)
    assert condition_module.prove() == condition
    for relative, pin in pins.items():
        assert inventory.pin(readback / relative) == pin
    for record in retained:
        assert inventory.pin(Path(record['path'])) == {k: record[k] for k in ('bytes', 'sha256')}
    write(output / 'all-small-files-SHA-readback.json', pins)
    proof = dict(at=datetime.datetime.now().astimezone().isoformat(), sequence='0010', seed=1337,
                 events=124, observations=2003, teacher_model_improvement_labels=148075, factor_rows=2003,
                 collection_protocol='original_failed_six_plus_completed_factor_repair_v1',
                 original_numeric_container=condition['original_failed_container'], original_numeric_exit_code=1,
                 factor_repair_container=condition['repair_container'], factor_repair_exit_code=0,
                 actual_local_collection_exit_code=0, legacy_SSH_transport_used=False,
                 all_small_outputs_and_source_SHA_read_back=True, source_gzip_full_SHA_reread_on112=True,
                 registered_original_archive_size_SHA_refreshed=True, all7_original_source_members_current_SHA_reread=True,
                 original_six_numeric_oracles_passed=True, original_factor_report=factor['factor_report'],
                 postconditions=postconditions, source_bound_structural_parser_evidence=parser_evidence,
                 semantic_ATOL_RTOL=[1e-8, 1e-8], factor_ATOL_RTOL=[1e-4, 1e-4],
                 contract_SHA=sha(contract_path), target_report=str(readback / 'output/verification/sequence-numeric-result.json'),
                 target_report_SHA=sha(v / 'sequence-numeric-result.json'),
                 original7_source_proof=source, source_stream_proof_SHA=sha(source_path),
                 source_client=client, source_client_SHA256=sha(client_path),
                 predecessor=predecessor, source_preserved=True, original_failed_scratch_preserved=True,
                 existing_tasks_modified=False, numerical_oracles_reexecuted=False,
                 Mac_SHA_or_numeric_computation=False, full46_accepted=False, priority_training_admitted=False)
    write(output / '0010-composite-source-target-factor-readback.json', proof)
    print(json.dumps(dict(collection_complete=True, original_numeric_exit_code=1, factor_repair_exit_code=0,
                          original_failure_preserved=True, proof_SHA256=sha(output / '0010-composite-source-target-factor-readback.json'),
                          index_advanced=False)))


if __name__ == '__main__':
    main()
