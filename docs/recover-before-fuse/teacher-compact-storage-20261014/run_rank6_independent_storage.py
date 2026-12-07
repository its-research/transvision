"""Read every member of the completed rank6 collection, one database at a time.

Storage fidelity is separate from the frozen numerical teacher oracles. This
entry point never grants numerical, cohort, training or paper acceptance.
"""
import argparse
import ast
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sqlite3
import sys
import time


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def pinned(path, digest):
    path = Path(path).absolute()
    if not path.is_file() or any(x.is_symlink() for x in (path, *path.parents)):
        raise ValueError('ordinary sealed input required')
    if sha(path) != digest:
        raise ValueError('pinned input SHA differs')
    return json.loads(path.read_bytes())


def admission(terminal, proof, inventory):
    if terminal.get('status') != 'completed':
        raise ValueError('collector completion required')
    if (proof.get('kind') != 'registered_teacher_compact_storage_v2' or
            proof.get('archive_sha256') != inventory['archive_sha256'] or
            proof.get('archive_bytes') != inventory['archive_bytes']):
        raise ValueError('original registered archive identity differs')
    if (len(proof['files']) != 35 or len(inventory['files']) != 35 or
            terminal.get('members') != 35 or
            sum(x['encoding'] == 'shared_witness_sqlite_v2+gzip' for x in proof['files']) != 5):
        raise ValueError('full rank6 member coverage required')
    if terminal['stored_bytes'] != proof['stored_bytes']:
        raise ValueError('collector terminal storage binding differs')


def runtime():
    cg = Path('/sys/fs/cgroup')
    assert sorted(os.sched_getaffinity(0)) == [0]
    assert (cg/'memory.max').read_text().strip() == str(2*1024**3)
    assert (cg/'memory.swap.max').read_text().strip() == '0'
    assert (cg/'pids.max').read_text().strip() == '64'
    quota, period = map(int, (cg/'cpu.max').read_text().split())
    assert quota == period
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert os.environ['NVIDIA_VISIBLE_DEVICES'] == 'void' and not glob.glob('/dev/nvidia*')


def native_scope(plan, receipt, sequence, registered_plan, original_database_sha):
    """Bind native member headers to original events/config, without numerics."""
    if (plan['fixture'] is not False or receipt['fixture'] is not False or
            plan['kind'] != 'rbf_paper_replay_v1' or
            receipt['kind'] != 'rbf_paper_replay_receipt_v1' or
            receipt['status'] != 'software_replay_completed'):
        raise ValueError('real completed native sequence required')
    sid = sequence['sequence_id']
    if (plan['expected_sequences'] != [sid] or receipt['completed_sequences'] != [sid] or
            plan['expected_events'] != sequence['events'] or
            receipt['completed_events'] != sequence['events'] or
            plan['events_sha256'] != sequence['events_sha256']):
        raise ValueError('original sequence event coverage differs')
    if (plan['configuration'] != registered_plan['configuration'] or
            plan['cache_sha256'] != registered_plan['cache_manifest']['sha256'] or
            plan['model_binding']['seed'] != 1337 or
            plan['model_binding']['model_sha256'] != registered_plan['final_refit_model_sha256'] or
            plan['model_binding']['checkpoint_sha256'] != registered_plan['checkpoint']['sha256'] or
            plan['model_binding']['dataset'] != 'spd' or plan['model_binding']['fit_split'] != 'train' or
            plan['protocol']['dataset'] != 'spd' or plan['protocol']['split'] != 'train'):
        raise ValueError('original configuration model or cache differs')
    if receipt['databases'] != {sid:{'path':'sequence-0.sqlite','sha256':original_database_sha}}:
        raise ValueError('original native database identity differs')


def original_factor_oracle(path):
    """Compile the unchanged function from its full pinned original source."""
    if sha(path) != '6186a90746ee0439a7a4815fa0747fc7b322b607b8bc9bd990045fb542f0ec98':
        raise ValueError('original factor oracle source differs')
    nodes = [n for n in ast.parse(Path(path).read_bytes()).body
             if isinstance(n, ast.FunctionDef) and n.name == 'verify_factors']
    if len(nodes) != 1 or nodes[0].decorator_list:
        raise ValueError('original factor function absent or ambiguous')
    namespace = dict(sqlite3=sqlite3,hashlib=hashlib,json=json,math=math)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace['verify_factors']


def forward_references(registered, contract, selected):
    index = pinned('/job/numeric-index.json', registered['numeric_reference_admission_sha256'])
    entry = next(x for x in index['seeds'] if x['seed']==1337)
    if entry['numeric_failures'] != 0:
        raise ValueError('final model numeric reference failures')
    proof = pinned('/job/forward-byte-proof.json', entry['prediction_byte_proof_sha256'])
    terminal = pinned('/reference/terminal.json', contract['reference_terminal_sha256'])
    manifest = pinned('/reference/reference-manifest.json', contract['reference_manifest_sha256'])
    if terminal['status'] != 'completed' or terminal['manifest_sha256'] != contract['reference_manifest_sha256']:
        raise ValueError('complete reference transport required')
    if [{k:x[k] for k in ('bytes','key','sha256','task')} for x in manifest['assets']] != registered['forward_outputs']:
        raise ValueError('original forward artifact coverage differs')
    groups = {s:[] for s in selected}; counts = {}
    for spec in registered['forward_outputs']:
        if spec != proof['artifacts'][spec['key']] or spec['key'] not in {'predictions-rank'+str(i) for i in range(4)}:
            raise ValueError('original forward asset binding differs')
        path = Path('/reference')/(spec['key']+'.jsonl')
        if path.is_symlink() or path.stat().st_size != spec['bytes'] or sha(path) != spec['sha256']:
            raise ValueError('original forward bytes differ')
        consumed_sha = hashlib.sha256(); consumed_bytes = 0
        with path.open('rb') as stream:
            for line in stream:
                consumed_sha.update(line); consumed_bytes += len(line)
                row = json.loads(line); sid = row['sequence_id']
                if row['row'] != counts.get(sid,0):
                    raise ValueError('original forward row ordering differs')
                counts[sid] = row['row']+1
                if sid in groups: groups[sid].append(row)
        if consumed_bytes != spec['bytes'] or consumed_sha.hexdigest() != spec['sha256']:
            raise ValueError('consumed original forward bytes changed')
    if len(counts) != 46 or sum(counts.values()) != entry['rows']:
        raise ValueError('complete original forward coverage differs')
    if any(not rows for rows in groups.values()):
        raise ValueError('selected final model rows absent')
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contract-sha256', required=True)
    args = parser.parse_args()
    contract = pinned('/job/contract.json', args.contract_sha256)
    assert contract['kind'] == 'rank6_independent_storage_cpu_contract_v1'
    runtime()
    output = Path('/output/verification'); output.mkdir(exist_ok=False)
    def progress(value):
        print(json.dumps(dict(value, observed_at=time.time())), flush=True)
    def deadline(*_):
        raise TimeoutError('four-hour storage readback wall limit reached')
    signal.signal(signal.SIGALRM, deadline); signal.alarm(14400)
    terminal = {'scientific_acceptance': False, 'full_teacher_target_acceptance': False,
                'contract_sha256': args.contract_sha256, 'started_at': time.time()}
    try:
        inventory = pinned('/job/inventory.json', contract['inventory_sha256'])
        producer_terminal = pinned('/collection/terminal.json', contract['terminal_sha256'])
        proof = pinned('/collection/collected/compact-storage.json', contract['manifest_sha256'])
        admission(producer_terminal, proof, inventory)
        names = {x['storage_receipt'] for x in proof['files'] if 'storage_receipt' in x}
        if names != set(contract['storage_receipts']):
            raise ValueError('storage receipt coverage differs')
        for name, digest in contract['storage_receipts'].items():
            rel = Path(name)
            if rel.is_absolute() or '..' in rel.parts:
                raise ValueError('unsafe receipt path')
            pinned(Path('/collection/collected')/rel, digest)
        for name, digest in contract['sources'].items():
            if sha('/job/'+name) != digest:
                raise ValueError('independent reader source changed')
        sys.path.insert(0, '/job')
        from verify_compact_teacher_collection import verify
        result = verify('/collection/collected', manifest_sha256=contract['manifest_sha256'],
                        inventory=inventory, scratch_parent=output,
                        max_scratch_bytes=8*1024**3, min_free_bytes=8*1024**3,
                        progress=progress)
        if result['members'] != 35 or len(result['databases']) != 5:
            raise ValueError('incomplete independent rank6 readback')
        coverage = pinned('/job/coverage.json', contract['coverage_sha256'])
        registered = pinned('/job/registered-plan.json', contract['registered_plan_file_sha256'])
        source_binding = pinned('/job/runtime-source-binding.json', contract['runtime_source_binding_sha256'])
        if source_binding['source_archive'] != registered['source'] or not source_binding['expected_runtime_sources']:
            raise ValueError('original runtime source archive binding differs')
        recipe = hashlib.sha256(json.dumps(registered,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        if recipe != coverage['recipe_sha256']:
            raise ValueError('registered original recipe differs')
        rank = coverage['ranks'][6]
        if rank['rank'] != 6 or rank['sha256'] != inventory['archive_sha256'] or rank['bytes'] != inventory['archive_bytes']:
            raise ValueError('full cohort rank binding differs')
        from verify_compact_teacher_collection import decoded_stream
        from compact_teacher_reader import open_compressed
        from verify_compact_teacher_native_rows import verify_native_rows
        groups = pinned('/job/rank6-original-events.json', contract['rank_events_sha256'])
        if set(groups) != {x['sequence_id'] for x in rank['expected_sequences']}:
            raise ValueError('original event group coverage differs')
        origins = pinned('/job/rank6-origins.json', contract['origins_sha256'])
        if set(origins) != set(groups):
            raise ValueError('original origin coverage differs')
        expected_factors = forward_references(registered, contract, groups)
        factor_oracle = original_factor_oracle('/job/frozen-factor-collector.py')
        entries = {x['original_name']:x for x in proof['files']}
        checked = []
        commit_reports = []
        factor_reports = {}
        for sequence in rank['expected_sequences']:
            prefix = 'rank-6/'+sequence['sequence_id']+'/'
            with decoded_stream('/collection/collected', entries[prefix+'plan.json']) as stream:
                plan = json.load(stream)
            with decoded_stream('/collection/collected', entries[prefix+'receipt.json']) as stream:
                receipt = json.load(stream)
            native_scope(plan, receipt, sequence, registered, entries[prefix+'sequence-0.sqlite']['original_sha256'])
            if plan['source_sha256'] != source_binding['expected_runtime_sources']:
                raise ValueError('original runtime source identities differ')
            entry = entries[prefix+'sequence-0.sqlite']
            with open_compressed(Path('/collection/collected')/entry['stored_name'],
                    stored_sha256=entry['stored_sha256'], decoded_sha256=entry['decoded_sha256'],
                    decoded_bytes=entry['decoded_bytes'], scratch_parent=output,
                    max_scratch_bytes=8*1024**3, min_free_bytes=8*1024**3) as db:
                report = verify_native_rows(db, plan, receipt, groups[sequence['sequence_id']],
                    lambda name: decoded_stream('/collection/collected', entries[prefix+name]))
                database = Path(next(r[2] for r in db.execute('PRAGMA database_list') if r[1]=='main'))
                sid = sequence['sequence_id']
                factor_reports[sid] = factor_oracle(database, expected_factors[sid], origins[sid])
            commit_reports.append(report)
            progress({'stage':'original_native_commit_readback', 'sequence':sequence['sequence_id'],
                      'events':report['events'], 'labels':report['labels']})
            checked.append(sequence)
        if len(checked) != 5 or sum(x['events'] for x in checked) != 703:
            raise ValueError('complete rank6 event scope required')
        result['original_native_sequence_headers_verified'] = checked
        result['original_native_commit_chain_reports'] = commit_reports
        result['original_runtime_sources_sha256'] = contract['runtime_source_binding_sha256']
        result['original_final_model_factor_reports'] = factor_reports
        result['rank6_factor_rows_verified'] = sum(x['rows'] for x in factor_reports.values())
        if result['rank6_factor_rows_verified'] != 19089 or len(factor_reports) != 5:
            raise ValueError('complete original rank6 factor row coverage required')
        result['all_rank6_final_model_factor_rows_verified'] = True
        result['native_commit_chain_and_factor_numeric_accepted'] = False
        # Bind all storage receipts to the inspected pre-launch bytes too.
        for name, digest in contract['storage_receipts'].items():
            if sha(Path('/collection/collected')/name) != digest:
                raise ValueError('storage fidelity receipt changed')
        pinned('/collection/terminal.json', contract['terminal_sha256'])
        pinned('/job/inventory.json', contract['inventory_sha256'])
        pinned('/collection/collected/compact-storage.json', contract['manifest_sha256'])
        for name, digest in contract['sources'].items():
            if sha('/job/'+name) != digest:
                raise ValueError('reader source changed during readback')
        with (output/'independent-storage.json').open('x') as dst:
            json.dump(result, dst, indent=2)
        terminal.update(status='completed', result_sha256=sha(output/'independent-storage.json'),
                        members=result['members'], databases=len(result['databases']),
                        witnesses=result['witnesses'])
    except BaseException as error:
        terminal.update(status='failed', error_type=type(error).__name__, error=str(error))
    terminal['finished_at'] = time.time()
    with (output/'terminal.json').open('x') as dst:
        json.dump(terminal, dst, indent=2)
    progress(terminal)
    return 0 if terminal['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
