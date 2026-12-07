"""Linux-only structural controls: no oracle import, database, or model calls."""
import argparse
import ast
import copy
import hashlib
from pathlib import Path
import platform
import sys
import unittest

import ordered_teacher_trajectory_adapter as adapter


def original():
    return copy.deepcopy(FUNCTION)


def candidate_call(function):
    return next(n for n in ast.walk(function) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and isinstance(n.func.value, ast.Name)
                and n.func.value.id == 'numeric' and n.func.attr == 'verify_candidate')


class StructuralControls(unittest.TestCase):
    def test_full_original_ast_round_trip_and_compile(self):
        value = original()
        changed = adapter.overlay_function(value)
        restored = adapter.restore_function(changed)
        self.assertEqual(adapter.shape(restored), adapter.shape(value))
        self.assertEqual(adapter.shape(value), adapter.shape(FUNCTION))
        compile(ast.Module(body=[changed], type_ignores=[]), '<structural-only>', 'exec')

    def test_all_original_assertions_retained_in_order(self):
        value = original()
        changed = adapter.overlay_function(value)
        # Restore the wrapper before traversal: wrapper depth can change BFS order.
        restored = adapter.restore_function(changed)
        before = [adapter.shape(n) for n in ast.walk(value) if isinstance(n, ast.Assert)]
        after = [adapter.shape(n) for n in ast.walk(restored) if isinstance(n, ast.Assert)]
        self.assertEqual(before, after)

    def test_only_one_selection_and_parent_reference_gate(self):
        value = adapter.overlay_function(original())
        names = [(n.func.value.id, n.func.attr) for n in ast.walk(value)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and isinstance(n.func.value, ast.Name)]
        self.assertEqual(names.count((adapter.OWNER, 'selection')), 1)
        self.assertEqual(names.count((adapter.SELECTION, 'result')), 1)
        self.assertEqual(names.count((adapter.OWNER, 'assert_complete_parent_refs')), 1)

    def test_wrong_original_numeric_arguments_rejected(self):
        for index in range(4):
            value = original()
            candidate_call(value).args[index] = ast.Constant(value='wrong')
            with self.subTest(index=index), self.assertRaises(ValueError):
                adapter.overlay_function(value)

    def test_duplicate_numeric_calls_rejected(self):
        value = original()
        value.body.append(ast.Expr(value=copy.deepcopy(candidate_call(value))))
        with self.assertRaises(ValueError):
            adapter.overlay_function(value)

    def test_missing_complete_orphan_assertion_rejected(self):
        value = original()
        guard = next(n for n in ast.walk(value) if isinstance(n, ast.Assert)
                     and isinstance(n.msg, ast.Constant)
                     and n.msg.value == adapter.ORPHAN_MESSAGE)
        guard.msg = ast.Constant(value='not the original guard')
        with self.assertRaises(ValueError):
            adapter.overlay_function(value)

    def test_duplicate_record_loop_rejected(self):
        value = original()
        loop = next(n for n in ast.walk(value) if isinstance(n, ast.For)
                    and isinstance(n.target, ast.Name) and n.target.id == 'record'
                    and isinstance(n.iter, ast.Name) and n.iter.id == 'records')
        value.body.append(copy.deepcopy(loop))
        with self.assertRaises(ValueError):
            adapter.overlay_function(value)

    def test_reserved_names_rejected(self):
        for name in (adapter.OWNER, adapter.SELECTION):
            value = original()
            value.body.append(ast.Expr(value=ast.Name(id=name, ctx=ast.Load())))
            with self.subTest(name=name), self.assertRaises(ValueError):
                adapter.overlay_function(value)

    def test_already_adapted_function_rejected(self):
        with self.assertRaises(ValueError):
            adapter.overlay_function(adapter.overlay_function(original()))

    def test_wrong_parent_function_or_signature_rejected(self):
        value = original()
        value.name = 'different_function'
        with self.assertRaises(ValueError):
            adapter.overlay_function(value)
        value = original()
        value.args.args[0].arg = 'different_path'
        with self.assertRaises(ValueError):
            adapter.overlay_function(value)

    def test_malformed_result_restore_rejected(self):
        value = adapter.overlay_function(original())
        call = next(n for n in ast.walk(value) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and isinstance(n.func.value, ast.Name)
                    and n.func.value.id == adapter.SELECTION)
        call.args.append(ast.Constant(value='unexpected'))
        with self.assertRaises(ValueError):
            adapter.restore_function(value)


if __name__ == '__main__':
    if platform.system() != 'Linux' or sys.flags.optimize:
        raise RuntimeError('Linux with assertions enabled required; do not run on Mac')
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != adapter.TRAJECTORY_SHA:
        raise ValueError('original frozen trajectory SHA required')
    functions = [n for n in ast.parse(raw).body
                 if isinstance(n, ast.FunctionDef) and n.name == 'verify_database']
    if len(functions) != 1:
        raise ValueError('one original frozen trajectory function required')
    FUNCTION = functions[0]
    unittest.main(argv=[sys.argv[0]], verbosity=2)
