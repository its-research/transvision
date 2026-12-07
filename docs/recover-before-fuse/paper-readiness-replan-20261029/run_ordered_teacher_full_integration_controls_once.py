"""Linux synthetic controls, explicit once marker, source/output SHA evidence.

Not a real-data qualification, pool launcher or experiment dispatcher.
"""
import datetime
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import time
import traceback
import unittest

ROOT = Path(__file__).resolve().parent
SOURCES = (
    'ordered_teacher_complete_result_stream.py',
    'check_ordered_teacher_complete_result_stream.py',
    'ordered_teacher_result_recording_adapters.py',
    'check_ordered_teacher_result_recording_adapters.py',
    'ordered_teacher_complete_driver_control.py',
    'check_ordered_teacher_complete_driver_control.py',
    'run_ordered_teacher_full_integration_controls_once.py',
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def main():
    if sys.platform != 'linux' or not __debug__:
        raise RuntimeError('Linux without optimized assertions required')
    if any(p.is_symlink() for p in (ROOT, *ROOT.parents)):
        raise ValueError('ordinary new preparation directory required')
    grant_path=ROOT/'actual-human-authorization.json'
    if not grant_path.is_file() or grant_path.is_symlink():
        raise ValueError('direct human grant required')
    grant=json.loads(grant_path.read_bytes())
    if (grant.get('approved') is not True or
            grant.get('scope')!='ordered_teacher_full_integration_synthetic_controls_once' or
            type(grant.get('maximum_attempts')) is not int or
            grant['maximum_attempts']!=1 or grant.get('automatic_retry') is not False):
        raise ValueError('exact unused synthetic-only grant required')
    output = ROOT/'full-integration-synthetic-controls-once'
    output.mkdir(exist_ok=False)
    start = time.monotonic()
    save(output/'started.json', {'at':datetime.datetime.now().astimezone().isoformat(),
                                 'automatic_retry':False})
    initial = {}
    terminal = {'passed':False, 'real_oracle_imported':False,
                'database_or_model_read':False, 'pool_started':False,
                'Mac_computation':False, 'live_tasks_changed':False,
                'numerical_or_speedup_qualification':False}
    try:
        for name in SOURCES:
            p=ROOT/name
            if not p.is_file() or p.is_symlink():
                raise ValueError('ordinary pinned preparation file required')
            raw=p.read_bytes()
            initial[name]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
            compile(raw,str(p),'exec',optimize=0)
        save(output/'source-pins.json',initial)
        suite=unittest.TestSuite()
        for i,name in enumerate((SOURCES[1],SOURCES[3],SOURCES[5])):
            spec=importlib.util.spec_from_file_location(f'synthetic_recording_controls_{i}',ROOT/name)
            module=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
        if suite.countTestCases()!=26:
            raise ValueError('all twenty-six declared controls required')
        log=io.StringIO()
        result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
        (output/'tests.log').write_text(log.getvalue())
        terminal.update(tests_run=result.testsRun,failures=len(result.failures),
                        errors=len(result.errors),skipped=len(result.skipped))
        if not result.wasSuccessful() or result.testsRun!=26 or result.skipped:
            raise ValueError('complete synthetic controls did not pass')
        for name,pin in initial.items():
            if sha(ROOT/name)!=pin['sha256']:
                raise ValueError('source changed during control execution')
        terminal['passed']=True
    except BaseException as error:
        terminal.update(error_type=type(error).__name__,error=str(error))
        (output/'failure-traceback.log').write_text(traceback.format_exc())
    terminal['wall_seconds']=time.monotonic()-start
    save(output/'terminal.json',terminal)
    pins={}
    for path in [grant_path,*(ROOT/name for name in SOURCES),*sorted(output.iterdir())]:
        if path.is_file():
            pins[str(path.relative_to(ROOT))]={'bytes':path.stat().st_size,'sha256':sha(path)}
    save(output/'complete-small-files-SHA-readback.json',{'files':pins,
         'all_sources_and_outputs_full_SHA_read':True,'automatic_retry':False})
    print(json.dumps(terminal))
    return 0 if terminal['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
