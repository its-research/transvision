"""Execute actual runner metadata assertions without imports, oracles or DB I/O."""
from pathlib import Path
import ast
import copy
import datetime
import hashlib
import json

P = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(folder, sid):
    contract = json.loads((folder/f'first{sid}-complete-cache-candidate-contract.json').read_bytes())
    docs = {}
    for key, pin in contract['metadata'].items():
        path = folder/pin['name']
        assert path.stat().st_size == pin['bytes'] and sha(path) == pin['sha256']
        docs[key] = json.loads(path.read_bytes())
    files = {Path(r['archive_member']).name: r for r in docs['source_preparation']['original_files']}
    return dict(contract=contract, docs=docs, source_files=files,
                report=docs['storage'], storage_proof=docs['independent_storage'], sealed=docs['sealed'])


def assertions(source):
    tree = ast.parse(source)
    allowed = {'contract', 'docs', 'source_files', 'report', 'storage_proof', 'sealed', 'len'}
    result = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert):
            continue
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)]
        if names & {'report', 'storage_proof', 'sealed'} and names <= allowed:
            assert all(isinstance(c.func, ast.Name) and c.func.id=='len' for c in calls)
            result.append(node)
    assert len(result) >= 7
    assert any("report['source_bytes']" in ast.unparse(x) for x in result)
    assert any("report['output_bytes']" in ast.unparse(x) for x in result)
    return result


def check(source, env):
    nodes = assertions(source)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'original-storage-metadata-assertions', 'exec'),
         {'__builtins__': {'len': len}}, env)
    assert env['contract']['resources']['scratch_identity_max_bytes'] >= env['sealed']['decoded_bytes']
    return len(nodes)


def fn(source, name):
    return ast.dump(next(n for n in ast.parse(source).body
                        if isinstance(n, ast.FunctionDef) and n.name==name), include_attributes=False)


def main():
    rows = json.loads((P/'storage-guard-fix-diff-proof.json').read_bytes())
    results = []
    for row in rows:
        sid = row['sequence']
        folder = P/('sequence'+sid)
        env = environment(folder, sid)
        new = Path(row['new_runner']['path']).read_text()
        old = Path(row['old_runner']['path']).read_text()
        count = check(new, copy.deepcopy(env))
        # Regression evidence: the preceding unused candidate fails its actual
        # source/decoded-byte assertions, before any numerical function runs.
        try:
            check(old, copy.deepcopy(env))
        except AssertionError:
            old_rejected = True
        else:
            raise AssertionError('Expected stale byte assertion did not reject')
        for name in ('independent_original_factors', 'full_inputs', 'runtime_contract'):
            assert fn(new, name) == fn(old, name)
        changes = [
            ('source_bytes', lambda e: e['contract']['original_database'].__setitem__('bytes', e['report']['source_bytes']-1)),
            ('decoded_bytes', lambda e: e['contract']['resources'].__setitem__('expected_decoded_scratch_bytes', e['report']['output_bytes']-1)),
            ('witness_count', lambda e: e['storage_proof'].__setitem__('witnesses', e['report']['witnesses']-1)),
            ('compact_SHA', lambda e: e['sealed'].__setitem__('decoded_sha256', '0'*64)),
            ('scratch_too_small', lambda e: e['contract']['resources'].__setitem__('scratch_identity_max_bytes', e['sealed']['decoded_bytes']-1)),
        ]
        rejected = []
        for name, mutate in changes:
            candidate = copy.deepcopy(env)
            mutate(candidate)
            try:
                check(new, candidate)
            except AssertionError:
                rejected.append(name)
            else:
                raise AssertionError('Bad physical metadata admitted: '+name)
        results.append(dict(sequence=sid, actual_runner_assertions_passed=count,
                            prior_unused_candidate_rejected_before_numerics=old_rejected,
                            tampered_metadata_rejected=rejected,
                            numerical_function_AST_unchanged=True))
    proof = dict(at=datetime.datetime.now().astimezone().isoformat(), results=results,
                 actual_metadata_assertions_executed=True, numerical_oracles_executed=False,
                 raw_or_compact_DB_opened=False, staging_or_model_calls=0)
    with (P/'actual-storage-guard-controls.json').open('x') as stream:
        json.dump(proof, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(sequences=len(results), negative_cases=25,
                          actual_metadata_passed=True, numerical_execution=False)))


if __name__ == '__main__':
    main()
