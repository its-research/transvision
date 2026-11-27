"""Copy the original admission prefix AST verbatim; replace only full replay orchestration."""
import ast
import copy
import json
from pathlib import Path
from single_event_common import record, require, sha

ROOT = Path(__file__).resolve().parent


def build():
    source = ROOT.parent / 'unit5-qualified-output-prefilter-bootstrap.py'
    require(sha(source) == '2514a096a2a7f62f3e6f8d20be787fa72ce5ef60ffd029693cd0e24833a0d03e', 'original bootstrap differs')
    tree = ast.parse(source.read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    original_try = next(n for n in main.body if isinstance(n, ast.Try))
    cut = next(i for i,n in enumerate(original_try.body) if isinstance(n,ast.Assign)
               and any(isinstance(x,ast.Name) and x.id=='out' for x in n.targets))
    prefix = copy.deepcopy(original_try.body[:cut])
    function = ast.parse('def admit_original_environment(task, root):\n    pass\n').body[0]
    function.body = prefix + [ast.parse('return manifest').body[0]]
    function = ast.fix_missing_locations(function)
    imports = '''"""Prepared ClearML single-transaction diagnostic. Requires a separate specific grant."""
from pathlib import Path
import hashlib, json, subprocess, sys, tarfile, tempfile, os, uuid
import requests
from clearml import Task
from clearml.backend_api.session import Session
sys.path.insert(0,str(Path(__file__).resolve().parent))
from single_event_common import require, verify, record, sha, database_head, verify_authorization
from run_single_event import write
'''
    tail = ast.parse((ROOT/'diagnostic_entry_tail.py').read_text())
    generated = imports + '\n' + ast.unparse(function) + '\n\n' + ast.unparse(tail) + '\n'
    path = ROOT/'diagnostic_clearml_entry.py'
    with path.open('x') as stream: stream.write(generated)
    rebuilt = ast.parse(generated)
    actual = next(n for n in rebuilt.body if isinstance(n,ast.FunctionDef) and n.name==function.name)
    require(ast.dump(ast.Module(body=actual.body[:-1],type_ignores=[]),include_attributes=False) ==
            ast.dump(ast.Module(body=original_try.body[:cut],type_ignores=[]),include_attributes=False),
            'original admission prefix AST differs')
    report = dict(original_bootstrap=record(source), generated_entry=record(path),
        copied_top_level_admission_statements=cut, original_admission_prefix_AST_identical=True,
        full_original_replay_entry_called=False, numerical_execution_performed=False)
    with (ROOT/'single-event-admission-prefix-proof.json').open('x') as stream:
        json.dump(report,stream,indent=2);stream.write('\n')
    print(json.dumps(report))


if __name__=='__main__':
    build()
