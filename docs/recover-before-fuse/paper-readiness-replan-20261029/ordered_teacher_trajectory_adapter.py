"""Unqualified, Linux-only candidate-call overlay for the frozen trajectory.

No dispatch, input download, numerical implementation, or task mutation here.
Real worker and full original/candidate comparisons remain separate gates.
"""
import ast
import copy
import hashlib
import inspect
import platform
from pathlib import Path
import sys

TRAJECTORY_SHA = '37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'
NUMERIC_SHA = '2aecc66e8c6667b8cf3dc1b6b70eda596049d9eab5cfc2a63ab29e9d5298eef5'
ORPHAN_MESSAGE = 'orphan or unverified witness rows'
OWNER = '_ordered_teacher_pool'
SELECTION = '_ordered_teacher_selection'


def require(value, message):
    if not value:
        raise ValueError(message)


def shape(node):
    return ast.dump(node, include_attributes=False)


def linux_only():
    require(platform.system() == 'Linux' and not sys.flags.optimize,
            'Linux with assertions enabled required; never compute on Mac')


def rewrite_lists(node, change):
    """Replace statements within their original block, including try bodies."""
    for field, value in ast.iter_fields(node):
        if isinstance(value, list):
            result = []
            for child in value:
                if isinstance(child, ast.stmt):
                    replacement = change(child)
                    result.extend(replacement)
                    for item in replacement:
                        rewrite_lists(item, change)
                else:
                    result.append(child)
                    if isinstance(child, ast.AST):
                        rewrite_lists(child, change)
            setattr(node, field, result)
        elif isinstance(value, ast.AST):
            rewrite_lists(value, change)


def overlay_function(function):
    """Pure AST preparation; contains no database access or oracle execution."""
    linux_only()
    require(isinstance(function, ast.FunctionDef) and function.name == 'verify_database',
            'original verify_database function required')
    require([a.arg for a in function.args.args] == ['path', 'expected_sha256', 'progress'],
            'original function signature required')
    require(not any(isinstance(n, ast.Name) and n.id in (OWNER, SELECTION)
                    for n in ast.walk(function)), 'reserved overlay names already used')
    original = copy.deepcopy(function)
    candidate = copy.deepcopy(function)
    loops = [n for n in ast.walk(candidate) if isinstance(n, ast.For)
             and isinstance(n.target, ast.Name) and n.target.id == 'record'
             and isinstance(n.iter, ast.Name) and n.iter.id == 'records']
    require(len(loops) == 1 and not loops[0].orelse, 'one original candidate loop required')
    calls = [n for n in ast.walk(candidate) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == 'numeric'
             and n.func.attr == 'verify_candidate']
    require(len(calls) == 1 and calls[0] in list(ast.walk(loops[0])),
            'one original numerical call inside candidate loop required')
    expected = ast.parse('numeric.verify_candidate(record, context, config, witness)', mode='eval').body
    require(shape(calls[0]) == shape(expected), 'original numerical arguments required')
    guards = [n for n in ast.walk(candidate) if isinstance(n, ast.Assert)
              and isinstance(n.msg, ast.Constant) and n.msg.value == ORPHAN_MESSAGE]
    require(len(guards) == 1, 'original complete orphan-witness assertion required')
    require(isinstance(guards[0].test, ast.Compare)
            and len(guards[0].test.comparators) == 1
            and isinstance(guards[0].test.comparators[0], ast.Name)
            and guards[0].test.comparators[0].id == 'refs', 'original parent reference set required')
    calls[0].func = ast.Attribute(value=ast.Name(id=SELECTION, ctx=ast.Load()),
                                  attr='result', ctx=ast.Load())
    calls[0].args = [ast.Name(id='record', ctx=ast.Load())]
    wrapped_loop = loops[0]
    marker = ast.parse(OWNER + '.assert_complete_parent_refs(refs)').body[0]
    changed = [0, 0]

    def insert(node):
        if node is wrapped_loop:
            changed[0] += 1
            # Deep-copy prevents recursively finding and wrapping this loop again.
            return [ast.With(items=[ast.withitem(
                context_expr=ast.parse(OWNER + '.selection(records, context, config)', mode='eval').body,
                optional_vars=ast.Name(id=SELECTION, ctx=ast.Store()))],
                body=[copy.deepcopy(node)], type_comment=None)]
        if node is guards[0]:
            changed[1] += 1
            return [copy.deepcopy(node), copy.deepcopy(marker)]
        return [node]

    rewrite_lists(candidate, insert)
    require(changed == [1, 1], 'exactly one loop wrapper and one extra reference gate required')
    restored = restore_function(candidate)
    require(shape(restored) == shape(original), 'all original statements and assertions must round-trip exactly')
    return ast.fix_missing_locations(candidate)


def restore_function(function):
    """Remove only this overlay, for independently inspectable AST comparison."""
    linux_only()
    restored = copy.deepcopy(function)
    found = [0, 0, 0]
    selection_call = ast.parse(OWNER + '.selection(records, context, config)', mode='eval').body
    marker = ast.parse(OWNER + '.assert_complete_parent_refs(refs)').body[0]

    def remove(node):
        if isinstance(node, ast.With) and len(node.items) == 1:
            item = node.items[0]
            if shape(item.context_expr) == shape(selection_call):
                require(isinstance(item.optional_vars, ast.Name) and item.optional_vars.id == SELECTION,
                        'original selection binding required')
                require(len(node.body) == 1 and isinstance(node.body[0], ast.For),
                        'only original record loop may be wrapped')
                found[0] += 1
                return [copy.deepcopy(node.body[0])]
        if shape(node) == shape(marker):
            found[1] += 1
            return []
        return [node]

    rewrite_lists(restored, remove)
    for node in ast.walk(restored):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == SELECTION:
                require(shape(node) == shape(ast.parse(SELECTION + '.result(record)', mode='eval').body),
                        'exact ordered result call required')
                original = ast.parse('numeric.verify_candidate(record, context, config, witness)', mode='eval').body
                node.func, node.args, node.keywords = original.func, original.args, original.keywords
                found[2] += 1
    require(found == [1, 1, 1], 'exact overlay must be present once')
    return ast.fix_missing_locations(restored)


def bind_original(module, source_path, pool):
    """Return an overlay callable; caller owns admitted input and pool lifetime."""
    linux_only()
    path = Path(source_path)
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == TRAJECTORY_SHA, 'frozen trajectory source required')
    require(Path(module.__file__).resolve() == path.resolve(), 'loaded original module path required')
    tree = ast.parse(raw)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'verify_database']
    require(len(functions) == 1, 'one frozen original function required')
    require(shape(ast.parse(inspect.getsource(module.verify_database)).body[0]) == shape(functions[0]),
            'loaded parent function must still match frozen source')
    numeric = Path(module.numeric.__file__)
    require(hashlib.sha256(numeric.read_bytes()).hexdigest() == NUMERIC_SHA,
            'loaded original numeric source required')
    candidate = overlay_function(functions[0])
    namespace = dict(vars(module))
    namespace[OWNER] = pool
    exec(compile(ast.Module(body=[candidate], type_ignores=[]),
                 '<unqualified-ordered-candidate-overlay>', 'exec', optimize=0), namespace)
    return namespace['verify_database']
