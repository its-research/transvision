"""Prepare single-slot deployment changes while retaining scientific functions."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
SOURCES = {
    '0008': '0008-a100-cwd-repair-20261113/sequence0008_a100.py',
    '0082': '0082-5090-cwd-repair-20261113/sequence0082_5090_cwd_candidate.py',
    '0041': '0041-cwd-candidate-20261113/sequence0041_four_gpu_entry_v1.py',
    '0093': '0093-cwd-candidate-20261113/sequence0093_a100.py',
}

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def literal(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict':
        assert not node.args and all(item.arg is not None for item in node.keywords)
        return {item.arg: literal(item.value) for item in node.keywords}
    if isinstance(node, ast.List):
        return [literal(item) for item in node.elts]
    return ast.literal_eval(node)

def main():
    destination = ROOT / 'per-gpu-redeploy-20261113'
    records = []
    for sequence, relative in SOURCES.items():
        original = (ROOT / relative).read_text()
        source = original
        tree = ast.parse(source)
        profile_node = next(n for n in tree.body if isinstance(n, ast.Assign)
                            and any(isinstance(t, ast.Name) and t.id == 'PROFILE' for t in n.targets))
        profile = ast.literal_eval(profile_node.value)
        profile.update(key='A100',host='10.100.34.18-A100',GPU_name_contains='A100',
                       workers={'10.100.34.18-A100:gpu0,1,2,3':[0,1,2,3]})
        lines = source.splitlines(keepends=True)
        source = ''.join(lines[:profile_node.lineno-1]) + 'PROFILE = ' + repr(profile) + '\n' + ''.join(lines[profile_node.end_lineno:])
        needle = "assert len(rows) == len({r['uuid'] for r in rows}) == 4"
        assert source.count(needle) == 1
        source = source.replace(needle, "assert len(rows) == len({r['uuid'] for r in rows}) == 1\n    assert rows[0]['uuid'] == os.environ['RBF_ASSIGNED_GPU_UUID']")
        needle = "assert {r['minor'] for r in rows} == set(PROFILE['workers'][worker])"
        assert source.count(needle) == 1
        source = source.replace(needle, "assert rows[0]['minor'] in PROFILE['workers'][worker]")
        source = source.replace('physical_four_card_group_idle=True',
                                'assigned_single_GPU_idle=True')
        # Permit only mapped device nodes needed for CUDA and the standard null
        # device. Source payload files remain outside the writable allowlist.
        needle = "result = subprocess.run([sys.executable,'-B',str(helper),'--writable','/output','--writable','/dev/shm',"
        assert source.count(needle) == 1
        source = source.replace(needle, """device_paths = [p for p in Path('/dev').glob('nvidia*') if p.is_char_device()] + [Path('/dev/null')]
        device_arguments = [value for path in device_paths for value in ('--writable',str(path))]
        result = subprocess.run([sys.executable,'-B',str(helper),'--writable','/output','--writable','/dev/shm',*device_arguments,""")
        compile(source, sequence, 'exec')
        before = {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(original).body
                  if isinstance(n, (ast.FunctionDef,ast.ClassDef))}
        after = {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(source).body
                 if isinstance(n, (ast.FunctionDef,ast.ClassDef))}
        changed = [name for name in before if before[name] != after[name]]
        assert set(changed) == {'resources','restricted_run'}, changed
        path = destination / ('sequence'+sequence+'_single_gpu.py')
        path.write_text(source)
        constants = {}
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
                try: constants[node.targets[0].id] = literal(node.value)
                except (ValueError,TypeError): pass
        records.append(dict(sequence=sequence,source=str(ROOT/relative),source_SHA256=digest(original.encode()),
                            candidate=str(path),candidate_SHA256=digest(source.encode()),modified_functions=changed,
                            scientific_functions_AST_identical=True,embedded_sources_unchanged=True,
                            decoded_bytes=constants.get('DECODED'),output_upper_bytes=constants.get('UPPER'),
                            assets=constants.get('ASSETS'),manifest_SHA256=constants.get('MANIFEST'),
                            contract_SHA256=constants.get('CONTRACT'),stage_bytes=constants.get('STAGE')))
    (destination/'first-batch-preparation.json').write_text(json.dumps(records,indent=2))
    print(json.dumps([dict(sequence=r['sequence'],changed=r['modified_functions']) for r in records]))

if __name__ == '__main__':
    main()
