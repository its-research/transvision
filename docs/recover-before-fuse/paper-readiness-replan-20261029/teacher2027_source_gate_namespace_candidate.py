"""Unexecuted Linux original source_gate diagnostic; no model, DB or ledger.

Run the unchanged sha and source_gate function ASTs in a read-only container
namespace, not the original module top level. No path monkeypatching is used.
"""
import ast
import datetime
import hashlib
import json
from pathlib import Path
import sys

FREEZE_SHA = 'f36f644f5f18fad3e5ab489edbc949e93bcab4efce22749dcb90211c8c8b27f7'
NAME = 'rbf-final-refit-full-forest-independent-CPU-v4-receipt-rows-20261004'
DIRECTORY = Path('/Volumes/Data/test/recover-before-fuse/source-freezes') / NAME


def exact_function(raw, pin, name):
    assert hashlib.sha256(raw).hexdigest() == pin
    nodes = [n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(nodes) == 1
    return nodes[0]


def original_functions(binding_raw, binding_pin, common_raw, common_pin, binding_path):
    nodes = [exact_function(common_raw, common_pin, 'sha'),
             exact_function(binding_raw, binding_pin, 'source_gate')]
    namespace = dict(Path=Path, hashlib=hashlib, json=json, __file__=str(binding_path))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<unchanged-original-source-gate>', 'exec'), namespace)
    return namespace['source_gate']


def inspect_namespace(directory):
    directory = Path(directory)
    assert directory == DIRECTORY
    freeze_path = directory/'source-freeze.json'
    assert not any(p.is_symlink() for p in (freeze_path, *freeze_path.parents))
    raw = freeze_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == FREEZE_SHA
    freeze = json.loads(raw)
    binding = directory/'rbf_final_refit_forest_binding.py'
    common = directory/'rbf_nested_seen_val_v2_common.py'
    gate = original_functions(binding.read_bytes(), freeze['sources'][binding.name],
                              common.read_bytes(), freeze['sources'][common.name], binding)
    before = {str(p): (p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns)
              for p in [freeze_path, *[directory/n for n in freeze['sources']],
                        *[Path(s['path']) for s in freeze['unchanged_independent_sources']]]}
    source_binding = gate()
    for name, prior in before.items():
        p = Path(name)
        assert not any(x.is_symlink() for x in (p, *p.parents))
        assert prior == (p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns)
    assert source_binding['driver_freeze_sha256'] == FREEZE_SHA
    assert not any(n in sys.modules for n in ('torch', 'sqlite3'))
    return dict(kind='unchanged_original_source_gate_namespace_diagnostic_only',
                at=datetime.datetime.now().astimezone().isoformat(),
                original_source_gate_executed=True, sources=len(freeze['sources']),
                external_sources=len(freeze['unchanged_independent_sources']),
                original_source_binding=source_binding, namespace_paths_not_monkeypatched=True,
                original_full_prerequisite_gate_executed=False,
                teacher_prerequisite_qualified=False, teacher_task_created=False,
                ledger_modified=False, acceptance_receipt_created=False,
                numerical_or_model_executed=False, automatic_retry=False)


if __name__ == '__main__':
    assert sys.platform == 'linux' and not sys.flags.optimize
    assert len(sys.argv) == 2
    output = Path(sys.argv[1])
    assert output.is_absolute() and output.is_relative_to('/output') and not output.exists()
    result = inspect_namespace(DIRECTORY)
    with output.open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result))
