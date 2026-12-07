"""Audit completed original raw-SQLite cases; never rerun numerical oracles."""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import sys

BASE = Path('/Volumes/Data/test/recover-before-fuse')
P = Path(__file__).resolve().parent
TASK = 'da292c8e4a084b689f8b1daedbc42cbd'
INDEX_SHA = 'c790f27d1b5637196f7bc4eb75435bda002bc0870c74407517abe227817d0cf9'
TEMPLATE_SHA = '6bfdc089985af5f758ecd7a8a1d63dab7b0a6ba14507dba88173ceaa83184188'
POSTCHECK_SHA = '61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc'
SPECS = {
    '0078': (5, '0b8c19c8927f66509e39c0b1bdb3e8aadd20b8988de9f03c91e5fdbbcc00f769'),
    '0087': (3, '31021c718aafbc85c8977dc85312b66e29d98adefd5f8a85e32a24a061c89f8f'),
    '0084': (2, 'af7f2a034410bc2682ba68c254547018256d9d3be2a6656b3d3401ed78ef659a'),
    '0077': (4, '8a19cc2b4f2f284f994c043eda10906d4dc65ab968959c46575bc75876a1808a'),
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def ordinary(path):
    assert path.is_absolute() and path.is_relative_to(BASE) and path.is_file()
    assert not any(p.is_symlink() for p in (path,*path.parents))
    return path


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def source_members(sid, contract, docs):
    rank, pin = SPECS[sid]
    index_path = BASE/'teacher1337-metadata-revalidation-20261023/current-original-artifact-and-phase-index-20261025/index.json'
    assert sha(ordinary(index_path)) == INDEX_SHA
    index = json.loads(index_path.read_bytes())
    inventory_path = P.parent/f'teacher-compact-storage-20261014/remaining-teacher-complete-inventory-readback-20261015/rank-{rank}.json'
    assert sha(ordinary(inventory_path)) == pin
    assert any(Path(row['path']).resolve() == inventory_path.resolve() and row['sha256'] == pin
               for row in index['source_pins'])
    inventory = json.loads(inventory_path.read_bytes())
    registered = next(r for r in index['registered_archives'] if r['rank'] == rank)
    assert contract['archive_sha256'] == inventory['archive_sha256'] == registered['registered_sha256']
    assert contract['archive_bytes'] == inventory['archive_bytes'] == registered['registered_bytes']
    expected = {Path(r['name']).name: r for r in inventory['files']
                if r['name'].startswith(f'rank-{rank}/{sid}/')}
    assert len(expected) == 7 and set(docs['members']['files']) == set(expected)
    source = docs['source_ready']
    files = {}
    for row in source['all7_selected_files_external_full_SHA_readback']:
        path = ordinary(Path(row['path']))
        name = path.name
        assert name in expected and name not in files
        pin = expected[name]
        assert row['archive_member'] == pin['name']
        assert path.stat().st_size == row['bytes'] == pin['bytes']
        assert sha(path) == row['sha256'] == pin['sha256']
        assert docs['members']['files'][name] == {'bytes': pin['bytes'], 'sha256': pin['sha256']}
        files[name] = path
    assert set(files) == set(expected)
    plan = json.loads(files['plan.json'].read_bytes())
    receipt = json.loads(files['receipt.json'].read_bytes())
    assert plan['expected_sequences'] == receipt['completed_sequences'] == [sid]
    events = plan['expected_events']
    assert type(events) is int and events > 0 and receipt['completed_events'] == events
    assert receipt['status'] == 'software_replay_completed'
    assert plan['fixture'] is receipt['fixture'] is False
    assert plan['configuration']['allocation'] == 'teacher'
    assert plan['protocol']['dataset'] == 'spd' and plan['protocol']['split'] == 'train'
    assert receipt['databases'] == {sid: {'path': 'sequence-0.sqlite', 'sha256': expected['sequence-0.sqlite']['sha256']}}
    return rank, inventory, expected, source, events


def exact_expected_runner(sid, rank, inventory, events):
    template = P/'sequence0078-original-raw-numeric-preparation/run_sequence0078_original_raw_numeric.py'
    assert sha(ordinary(template)) == TEMPLATE_SHA
    raw = template.read_text()
    if sid == '0078':
        assert rank == 5 and events == 40
        return raw
    replacements = [
        ('0078', sid), ("proof['rank'] == 5", "proof['rank'] == "+str(rank)),
        ('rank-5/', f'rank-{rank}/'), ('50298166260', str(inventory['archive_bytes'])),
        ('8802e2cdd64f6f990c45160379511b155c60f41eb59760669b6ee2c53c9f5a4b', inventory['archive_sha256']),
        ('== 40', '== '+str(events)),
    ]
    for old, new in replacements:
        assert old in raw
        raw = raw.replace(old, new)
    return raw


def numeric_fields(sid, events, db_sha, report, common):
    assert report['sequence_id'] == sid and report['seed'] == 1337 and report['source_task'] == TASK
    assert report['unchanged_six_oracles_complete'] is True
    assert report['original_raw_SQLite_no_compact_adapter'] is True
    assert report['original_database_sha256'] == db_sha
    numeric = report['numeric']
    assert numeric['database_sha256'] == db_sha and numeric['targets']['events'] == events
    context = numeric['runtime_raw_cache203_context']
    assert context['complete_original_sequence'] is True
    assert context['sequence_id'] == sid and context['seed'] == 1337
    for key, value in common.COMMON.items():
        assert context[key] == value
    assert numeric['action']['capacity_undecided_counted_as_optimal'] is False
    for key in ('structure','fresh_state','action','runtime_raw_cache203_context','targets'):
        assert numeric[key]['atol'] == numeric[key]['rtol'] == 1e-8
    return common.original_postconditions(numeric)


def audit(sid, collected):
    assert not sys.flags.optimize
    postcheck = P/'postcheck_original_rank6_completed.py'
    assert sha(ordinary(postcheck)) == POSTCHECK_SHA
    common = module(postcheck, 'frozen_teacher_postcondition_reader')
    pins = json.loads(ordinary(collected/'all-attempt-files-full-SHA-readback.json').read_bytes())
    for name, pin in pins.items():
        rel = Path(name)
        assert not rel.is_absolute() and '..' not in rel.parts
        path = ordinary(collected/rel)
        assert Path(pin['path']) == path and path.stat().st_size == pin['bytes'] and sha(path) == pin['sha256']
    contract_path = ordinary(collected/f'sequence{sid}-original-raw-numeric-contract.json')
    contract = json.loads(contract_path.read_bytes())
    assert contract['kind'] == f'original_teacher1337_sequence{sid}_raw_six_oracles_v1'
    assert contract['sequence_id'] == sid and contract['seed'] == 1337 and contract['source_task'] == TASK
    assert contract['first_numeric_attempt_only'] is True and contract['prior0010_failure_retried'] is False
    assert contract['input_manifest_sha256'] == '5fc8aaf8fe0d78d1aa864b5860952aba43c1631e35a5594a800c865e0bb0e7de'
    assert contract['ATOL_RTOL'] == [1e-8,1e-8]
    assert contract['image'] == 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
    docs = {}
    for key, pin in contract['metadata'].items():
        path = ordinary(collected/pin['name'])
        assert path.stat().st_size == pin['bytes'] and sha(path) == pin['sha256']
        docs[key] = json.loads(path.read_bytes())
    assert contract['metadata']['sources']['sha256'] == 'b0f8a69a11f9a677f55470af50834f59dc3d0f8f632aa488893cd6d864e19a47'
    assert contract['metadata']['constructor']['sha256'] == '85d9b2fcb8e02fc841dea9984d90fe23b9e2914a168eb25df383f08d88825b1f'
    rank, inventory, expected, source, events = source_members(sid, contract, docs)
    assert contract['expected_events'] == events
    runner = ordinary(collected/contract['runner']['name'])
    assert runner.read_text() == exact_expected_runner(sid,rank,inventory,events)
    assert sha(runner) == contract['runner']['sha256']
    validator = module(runner, 'source_only_original_raw_'+sid)
    validator.validate_source_proof(source, docs['members']['files'])
    result_path = ordinary(collected/'output/verification/sequence-numeric-result.json')
    report = json.loads(result_path.read_bytes())
    end = json.loads(ordinary(collected/'output/verification/terminal.json').read_bytes())
    supervisor = json.loads(ordinary(collected/'numeric-supervisor-terminal.json').read_bytes())
    assert supervisor['observed_container_exit_code'] == 0
    assert end['status'] == 'completed' and end['sequence_numeric_passed'] is True
    assert end['contract_sha256'] == report['contract_sha256'] == sha(contract_path)
    assert end['numeric_result_sha256'] == sha(result_path)
    db_sha = expected['sequence-0.sqlite']['sha256']
    postconditions = numeric_fields(sid,events,db_sha,report,common)
    numeric = report['numeric']
    return {'at': datetime.datetime.now().astimezone().isoformat(), 'sequence': sid,
            'seed': 1337, 'source_task': TASK, 'source_format': 'original_raw_SQLite',
            'events': events, 'original_database_SHA': db_sha,
            'all_seven_original_member_SHA_reread': True,
            'all_collected_file_SHA_rechecked': True,
            'raw_runner_original_scientific_body_byte_exact': True,
            'postconditions': postconditions,
            'complete_scoped_six_oracle_source_postcheck_passed': True,
            'observations': numeric['causal']['observations'],
            'teacher_model_improvement_labels': numeric['targets']['labels'],
            'fresh_states': numeric['fresh_state']['states'],
            'predictions': numeric['fresh_state']['predictions'],
            'result_file': str(result_path), 'result_file_SHA': sha(result_path),
            'ATOL_RTOL': [1e-8,1e-8], 'actual_container_exit_code': 0,
            'numeric_oracles_reexecuted': False, 'model_improvement_not_identity_risk': True,
            'factor_reference_and_source_aware_full46_join_still_required': True,
            'full46_accepted': False, 'priority_training_admitted': False,
            'full_A_K_complete': False, 'source_deleted': False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sequence', choices=sorted(SPECS), required=True)
    ap.add_argument('--collected', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    assert args.collected.is_absolute() and args.collected.is_relative_to(BASE)
    assert args.output.is_absolute() and args.output.is_relative_to(BASE) and not args.output.exists()
    result = audit(args.sequence,args.collected)
    with args.output.open('x') as stream:
        json.dump(result,stream,indent=2)
        stream.write('\n')
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
