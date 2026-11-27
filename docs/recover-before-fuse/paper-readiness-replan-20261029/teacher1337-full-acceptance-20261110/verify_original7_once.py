"""Linux source stream receiver for the reviewed 0010 composite continuation.

This receives each original file once, hashes all bytes, requires exact EOF and
saves only small evidence. It never interprets SQLite or reruns numerical checks.
"""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import os
import shutil
import sys

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
PREP_SHA = '8563160ae7111d8cee91b89c68a9beb5cf8fd8275d0e2413482fa3b5e22a062f'
CONDITION = Path('/home/lbin/rbf-0010-source7-composite-condition-candidate-20261101/composite_condition.py')
CONDITION_SHA = 'ca4d66d71f92700f2581dc398fa3ff6be7666dc661864d4b5b5dacec5fa3bc00'
PRIOR_NAME = 'original1337-twentyfour-targets-twentyfour-factors-current-source-join-20261110.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def now():
    return datetime.datetime.now().astimezone().isoformat()


def prior24():
    index = ROOT / 'index24-output' / PRIOR_NAME
    value = json.loads(index.read_bytes())
    assert value['full_scoped_qualified_sequences'] == 24
    assert value['full_scoped_qualified_events'] == 3425 and value['factor_qualified_rows'] == 89628
    assert '0094' in value['full_scoped_qualified_sequence_ids']
    assert '0010' not in value['full_scoped_qualified_sequence_ids']
    assert value['supersedes_current_index_SHA'] == '7f4c2aa0f6c9833c76a5922b7a9d0c581102b6fc86a50031a3a092b4ec8d7eb7'
    terminal = json.loads((ROOT / '0094-index24-terminal.json').read_bytes())
    assert terminal['state']['ExitCode'] == 0 and terminal['state']['Status'] == 'exited'
    manifest = ROOT / '0094-index24-archive-manifest.json'
    archive = json.loads(manifest.read_bytes())
    assert archive['members']['index24/' + PRIOR_NAME]['sha256'] == sha(index)
    external_path = ROOT / 'index24-external-preservation-once/saved-external-full-SHA-proof.json'
    external = json.loads(external_path.read_bytes())
    assert external['external_saved_archive_and_all_members_full_SHA_passed_on112'] is True
    assert external['expected_manifest_SHA256'] == sha(manifest)
    assert external['archive_SHA256'] == archive['archive_SHA256'] and external['exact_EOF'] is True
    return dict(index_path=str(index), index_SHA256=sha(index),
                external_preservation_SHA256=sha(external_path), qualified_sequences=24)


def read_seven(stream, files, file_complete):
    assert len(files) == 7 and len({f['path'] for f in files}) == 7
    result = []
    for i, row in enumerate(files):
        assert type(row['bytes']) is int and row['bytes'] > 0
        digest = hashlib.sha256()
        count = 0
        while count < row['bytes']:
            block = stream.read(min(4 * 1024**2, row['bytes'] - count))
            assert block, 'truncated source file: ' + row['path']
            digest.update(block)
            count += len(block)
        assert count == row['bytes'] and digest.hexdigest() == row['sha256'], row['path']
        item = {key: row[key] for key in ('path', 'bytes', 'sha256')}
        result.append(item)
        file_complete(i, item)
    assert stream.read(1) == b'', 'trailing bytes after the seven complete files'
    return result


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize and len(sys.argv) == 4
    plan_path, expected, output = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    assert plan_path == ROOT / 'source7-plan-0010.json' and output == ROOT / 'source7-0010-once'
    assert not any(p.is_symlink() for p in (plan_path, *plan_path.parents, output))
    assert sha(plan_path) == expected
    plan = json.loads(plan_path.read_bytes())
    assert plan['sequence'] == '0010' and plan['Mac_SHA_or_numeric_computation'] is False
    prep = ROOT / '0010-original7-source-preparation.json'
    assert sha(prep) == plan['source_preparation_SHA256'] == PREP_SHA
    original = json.loads(prep.read_bytes())
    assert original['original_files'] == plan['files'] and original['total_bytes'] == 8027768999
    predecessor = prior24()
    assert sha(CONDITION) == CONDITION_SHA
    spec = importlib.util.spec_from_file_location('original_0010_failed_plus_factor_repair', CONDITION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    condition = module.prove()
    assert condition['original_exit_code'] == 1 and condition['repair_exit_code'] == 0
    assert shutil.disk_usage(ROOT).free > 8 * 1024**3 + 32 * 1024**2
    output.mkdir(exist_ok=False)
    save(output / 'start.json', dict(at=now(), pid=os.getpid(), sequence='0010',
         plan_SHA256=expected, receiver_SHA256=sha(__file__), predecessor=predecessor,
         composite_condition=condition, source_preparation_SHA256=PREP_SHA,
         remote_payload_saved=False, Mac_SHA_or_numeric_computation=False))
    try:
        def completed(i, item):
            save(output / ('file-%02d-complete.json' % (i + 1)), dict(at=now(), **item))
        files = read_seven(sys.stdin.buffer, plan['files'], completed)
        assert module.prove() == condition and sha(prep) == PREP_SHA
        proof = dict(at=now(), sequence='0010', seed=1337, files=files,
                     total_bytes=8027768999, exact_EOF=True, all7_full_source_SHA_passed_on112=True,
                     source_preparation_SHA256=PREP_SHA, plan_SHA256=expected,
                     receiver_SHA256=sha(__file__), composite_condition=condition,
                     original_failed_attempt_preserved=True, remote_payload_saved=False,
                     Mac_SHA_or_numeric_computation=False, predecessor=predecessor,
                     actual_client_exit_code_still_required=True,
                     collection_pending=True, index_advanced=False, full46_accepted=False)
        save(output / 'complete-source-seven.json', proof)
        print(json.dumps(proof), flush=True)
    except BaseException as exc:
        save(output / 'failure.json', dict(at=now(), error_type=type(exc).__name__,
             error=str(exc), automatic_retry=False, existing_evidence_preserved=True))
        raise


if __name__ == '__main__':
    main()
