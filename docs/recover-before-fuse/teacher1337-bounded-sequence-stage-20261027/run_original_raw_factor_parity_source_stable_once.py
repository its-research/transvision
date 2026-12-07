"""Read-only final-model factor parity; does not repeat teacher target oracles."""
import argparse
import ast
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import time
import traceback

FROZEN_SHA = '6186a90746ee0439a7a4815fa0747fc7b322b607b8bc9bd990045fb542f0ec98'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def regular(path):
    path = Path(path).absolute()
    assert path.is_file() and not any(p.is_symlink() for p in (path, *path.parents))
    return path


def frozen_factor(path):
    assert sha(regular(path)) == FROZEN_SHA
    nodes = [n for n in ast.parse(Path(path).read_bytes()).body
             if isinstance(n, ast.FunctionDef) and n.name == 'verify_factors']
    assert len(nodes) == 1 and not nodes[0].decorator_list
    ns = dict(sqlite3=sqlite3, hashlib=hashlib, json=json, math=math)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), ns)
    return ns['verify_factors'], hashlib.sha256(
        ast.get_source_segment(Path(path).read_text(), nodes[0]).encode()).hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--contract', type=Path, required=True)
    ap.add_argument('--contract-sha256', required=True)
    a = ap.parse_args()
    assert not __import__('sys').flags.optimize
    assert sha(regular(a.contract)) == a.contract_sha256
    contract = json.loads(a.contract.read_bytes())
    assert contract['kind'] == 'original1337_scoped_raw_final_model_factor_parity_v1'
    assert contract['source_task'] == 'da292c8e4a084b689f8b1daedbc42cbd'
    assert contract['no_added_resource_caps'] and contract['full46_accepted'] is False
    assert len(contract['cases']) == 4
    output = Path('/output')
    write(output/'started.json', dict(at=time.time(), contract_sha256=a.contract_sha256,
          CPU_affinity_observed=sorted(os.sched_getaffinity(0)),
          new_CPU_RAM_affinity_BLAS_CUDA_caps=False, numeric_scope='final_model_factors_only'))
    start = time.monotonic()
    failure = None
    try:
        import numpy
        assert numpy.__version__ == '1.26.4'
        verify, ast_sha = frozen_factor('/job/frozen-factor-collector.py')
        assert ast_sha == contract['frozen_factor_function_source_SHA']
        root = Path('/reference')
        for name, pin in contract['reference_receipts'].items():
            assert sha(regular(root/name)) == pin
        manifest = json.loads((root/'reference-manifest.json').read_bytes())
        terminal = json.loads((root/'terminal.json').read_bytes())
        assert terminal['status'] == 'completed' and terminal['verified_files'] == 4
        assert terminal['verified_bytes'] == 93178447
        assert terminal['manifest_sha256'] == contract['reference_receipts']['reference-manifest.json']
        assert manifest['assets'] == contract['reference_assets']
        groups = {row['sequence']: [] for row in contract['cases']}
        counts = {}
        for row in manifest['assets']:
            path = regular(root/(row['key']+'.jsonl'))
            assert path.stat().st_size == row['bytes'] and sha(path) == row['sha256']
            h = hashlib.sha256()
            consumed = 0
            with path.open('rb') as stream:
                for line in stream:
                    h.update(line)
                    consumed += len(line)
                    item = json.loads(line)
                    sid = item['sequence_id']
                    assert item['row'] == counts.get(sid, 0)
                    counts[sid] = item['row']+1
                    if sid in groups:
                        groups[sid].append(item)
            assert consumed == row['bytes'] and h.hexdigest() == row['sha256']
        assert len(counts) == 46 and sum(counts.values()) == 229212
        results = []
        for case in contract['cases']:
            sid = case['sequence']
            directory = Path('/source')/sid
            for row in case['members']:
                path = regular(directory/Path(row['name']).name)
                assert path.stat().st_size == row['bytes'] and sha(path) == row['sha256']
            plan = json.loads((directory/'plan.json').read_bytes())
            receipt = json.loads((directory/'receipt.json').read_bytes())
            assert plan['expected_sequences'] == receipt['completed_sequences'] == [sid]
            assert plan['expected_events'] == receipt['completed_events'] == case['events']
            assert receipt['status'] == 'software_replay_completed'
            assert plan['fixture'] is receipt['fixture'] is False
            binding = plan['model_binding']
            for key, pin in contract['native_model_binding'].items():
                assert binding[key] == pin
            assert plan['cache_sha256'] == contract['cache_manifest_SHA']
            assert plan['configuration'] == contract['configuration']
            assert receipt['databases'][sid]['sha256'] == case['original_database_SHA']
            database = regular(directory/'sequence-0.sqlite')
            assert sha(database) == case['original_database_SHA']
            assert len(groups[sid]) == case['observations']
            observed = verify(database, groups[sid], case['origin_us'])
            assert observed['rows'] == case['observations']
            assert observed['atol'] == observed['rtol'] == 1e-4
            assert sha(database) == case['original_database_SHA']
            item = dict(sequence=sid, original_database_SHA=case['original_database_SHA'],
                        original_factor_report=observed, source_rank=case['rank'],
                        teacher_target_oracles_reexecuted=False)
            results.append(item)
            write(output/('factor-'+sid+'.json'), item)
            print(json.dumps(dict(phase='original_factor_parity_complete', **item)), flush=True)
        assert sum(x['original_factor_report']['rows'] for x in results) == 4590
        for row in manifest['assets']:
            assert sha(root/(row['key']+'.jsonl')) == row['sha256']
        assert sha(a.contract) == a.contract_sha256
        write(output/'result.json', dict(at=datetime.datetime.now().astimezone().isoformat(),
              source_task=contract['source_task'], seed=1337, cases=results,
              frozen_factor_source_SHA=FROZEN_SHA, frozen_factor_function_source_SHA=ast_sha,
              total_rows=4590, original_ATOL_RTOL=[1e-4, 1e-4],
              complete46_forward_reference_rows=229212,
              teacher_target_oracles_reexecuted=False, full46_accepted=False,
              priority_training_admitted=False, formal_I_benchmark=False))
    except BaseException:
        failure = traceback.format_exc()
        write(output/'failure.json', dict(traceback=failure, automatic_retry=False))
        raise
    finally:
        write(output/'terminal.json', dict(failure=failure,
              elapsed_seconds=time.monotonic()-start, automatic_retry=False,
              teacher_modified=False, source_deleted=False, full46_accepted=False))


if __name__ == '__main__':
    main()
