"""Local native integration and parity-failure controls for measurement only."""
import ast
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

from measure_thread_scaling import measure
from threaded_factors import ThreadedRestrictedFactors

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'teacher-compact-storage-20261014/recovery2027-frozen-source-inspection-20261015/transvision/models/event_track_v2x'
ns = dict(dataclass=dataclass, math=math)
for filename, names in [('identity_forest.py', {'IdentityNode', 'ForestFactors'}),
                        ('recovery_off_tracking.py', {'HistoryRestriction', 'RestrictedFactors'})]:
    nodes = [n for n in ast.parse((SOURCE / filename).read_text()).body
             if isinstance(n, ast.ClassDef) and n.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, 'exec'), ns)

with tempfile.TemporaryDirectory() as temporary:
    library = Path(temporary) / 'native.so'
    subprocess.run(['g++', '-O3', '-std=c++17', '-shared', '-fPIC', '-pthread',
                    str(HERE / 'restricted_children.cpp'), '-o', str(library)], check=True)
    nodes = tuple(ns['IdentityNode'](str(i), i % 2, i, i, str(i)) for i in range(9))
    factors = ns['ForestFactors'](nodes, tuple(tuple((p, 0.) for p in range(-1, i)) for i in range(9)))
    original = ns['RestrictedFactors'](factors, ns['HistoryRestriction']([]))
    result = measure(original, (-1,) * 8, library,
                     provenance={'kind': 'synthetic-test', 'not_real_event': True},
                     threads=(1, 2, 4, 8), repeats=3)
    assert len(result['samples']) == 12
    assert len(result['baseline_samples']) == 3
    assert result['median_baseline_call_seconds'] >= 0
    assert all(r['setup_plus_call_seconds'] >= r['wall_seconds'] for r in result['samples'])
    assert all(r['observed_native_workers'] == min(r['threads'], 9) for r in result['samples'])
    # Deterministic CPU clock: constructor cost must not disappear from totals.
    with patch('measure_thread_scaling.time.process_time',
               side_effect=(float(i) for i in range(100))):
        accounting = measure(original, (-1,) * 8, library,
                             provenance={'kind': 'CPU-accounting-control'},
                             threads=(2,), repeats=3)
    assert all(r['setup_process_CPU_seconds'] == 1.0
               and r['process_CPU_seconds'] == 1.0
               and r['setup_plus_call_process_CPU_seconds'] == 2.0
               for r in accounting['samples'])
    class WrongOrder(ThreadedRestrictedFactors):
        def children(self, prefix):
            return tuple(reversed(super().children(prefix)))
    class WrongRoots(ThreadedRestrictedFactors):
        def roots(self, prefix):
            value = super().roots(prefix)
            return value + (99,) if len(prefix) == 9 else value
    rejected = []
    for factory in (WrongOrder, WrongRoots):
        try:
            measure(original, (-1,) * 8, library, provenance={'kind': 'negative-control'},
                    threads=(2,), repeats=3, factory=factory)
        except AssertionError:
            rejected.append(factory.__name__)
        else:
            raise AssertionError('corruption accepted')
    report = dict(passed=True, samples=len(result['samples']), rejected=rejected,
                  constructor_CPU_cost_included=True,
                  code_sha256=hashlib.sha256((HERE / 'measure_thread_scaling.py').read_bytes()).hexdigest(),
                  scope='local measurement tool integration, not Linux/real-event performance',
                  formal_threads_selected=False)
    (HERE / 'thread-scaling-tool-validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
