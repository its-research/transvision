import copy
import unittest
from pathlib import Path

import cpu4_join_candidate as adapter

ROOT = Path(__file__).resolve().parent


def config(units):
    validator = (ROOT / 'production_entry.py').read_text()
    pins = adapter.constants(validator)['SOURCES']
    return dict(kind='V2V_CPU4_strict_join_sources_v1', selected_units=units,
        units={str(n): dict(routes={k: '1'*32 for k in
            (('fresh_state', 'causal', 'conditional_action_search') if n == 14 else ('fresh_state',))},
            runtime_route_sha256='2'*64) for n in units}, tasks={'1'*32:'3'*64},
        production_entry_sha256=adapter.digest(validator.encode()), parallel_sources=pins,
        qualification=dict(task=adapter.CONTROL_TASK, key='cpu4-full-unit0-qualification',
            bytes=12345, sha256='4'*64, worker_source_sha256=adapter.CONTROL_WORKER_SHA),
        inspector_sha256=adapter.INSPECTOR_SHA)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.validator = (ROOT / 'production_entry.py').read_text()

    def test_frozen_join_and_other_checks_preserved(self):
        for label, selected in [('pair14', [14]), ('pair41', [41]), ('batchA', [50, 59, 68])]:
            original = (ROOT / ('original-join-' + label + '.py')).read_text()
            out = adapter.derive_cpu4_join(original, selected, config(selected), self.validator)
            before, after = adapter.constants(original), adapter.constants(out)
            self.assertEqual(before['ORIGINAL_JOIN'], after['ORIGINAL_JOIN'])
            self.assertEqual(after['SPECS'], [s for s in before['SPECS'] if s['unit'] in selected])
            for field in ('FRESH_PINS', 'FRESH_ROUTE', 'FRESH_LINUX_CODE', 'RAW_BUNDLE', 'CONTROL', 'ORIGINAL_STRUCTURE'):
                self.assertEqual(before[field], after[field])
            self.assertIn("if actual==j.SEMANTIC_ENTRY:", out)
            self.assertIn("assert actual==CAUSAL_CODE and b['original_entry_sha256']==j.SEMANTIC_ENTRY", out)
            self.assertIn("assert c['database']==r['database'] and c['archive']==r['archive']", out)
            self.assertIn("exec(compile(ast.Module(body=[loop],type_ignores=[]),str(original),'exec'),ns)", out)
            self.assertNotIn(53, [s['unit'] for s in after['SPECS']])

    def test_routes_only_change_requested_kinds_and_preserve_53(self):
        base = dict(raw='raw', factors='factor', structure='shape', causal='causal', conditional_action_search='cond', fresh_state='old')
        c = config([14, 41, 50])
        self.assertEqual(adapter.configured_routes(base, 53, c), base)
        result = adapter.configured_routes(base, 41, c)
        self.assertEqual(result, {**base, 'fresh_state':'1'*32})
        result = adapter.configured_routes(base, 14, c)
        self.assertEqual(result, {**base, 'fresh_state':'1'*32, 'causal':'1'*32, 'conditional_action_search':'1'*32})

    def test_rejects_broadened_routes_and_wrong_bindings(self):
        valid = config([41])
        mutants = []
        for field, value in [('production_entry_sha256', '0'*64), ('inspector_sha256', '0'*64)]:
            d=copy.deepcopy(valid); d[field]=value; mutants.append(d)
        d=copy.deepcopy(valid); d['units']['41']['routes']['causal']='1'*32; mutants.append(d)
        d=copy.deepcopy(valid); d['qualification']['task']='0'*32; mutants.append(d)
        d=copy.deepcopy(valid); d['selected_units']=[53]; mutants.append(d)
        d=copy.deepcopy(valid); d['tasks']['2'*32]='5'*64; mutants.append(d)
        d=copy.deepcopy(valid); d['units']['41']['routes']['fresh_state']=next(iter(adapter.OLD_TASKS)); mutants.append(d)
        for mutation in mutants:
            with self.assertRaises(AssertionError):
                adapter.validate_config(mutation, [41], self.validator)

    def test_refuses_a_different_frozen_join_or_ambiguous_marker(self):
        src=(ROOT/'original-join-pair41.py').read_text()
        marker='    j.require_complete_qualification()\n'
        with self.assertRaises(AssertionError):
            adapter.derive_cpu4_join(src.replace(marker, marker*2), [41], config([41]), self.validator)
        with self.assertRaises(AssertionError):
            adapter.derive_cpu4_join(src, [53], config([53]), self.validator)


if __name__ == '__main__':
    unittest.main()
