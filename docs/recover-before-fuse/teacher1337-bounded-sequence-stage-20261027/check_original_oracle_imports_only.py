"""Load the original six teacher oracles without opening a DB or computing labels.

This is a software/runtime import preflight, not numerical retry authority.
The original acceptor validates its unchanged nested source freezes.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import sys

B = Path('/Volumes/Data/test/recover-before-fuse')
F = B / 'source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005'
PINS = {
    'accept_final_refit_capacity_teacher.py': '12157ddf3ee7abb5d6f2f66843cbc431a5eabb267dbc276fd28ef76cab95bb67',
    'rbf_nested_seen_val_v2_common.py': '58e616f116155b9bd2a9f0ed52b6b0ebc47895c6e9957271a6d88db51b6502ec',
    'rbf_final_refit_teacher_binding.py': 'c01465109d7fdd7cf7fbbd31769a47235b5a228f638284ff852fd58986d20d96',
    'collect_final_refit_capacity_teacher.py': '6186a90746ee0439a7a4815fa0747fc7b322b607b8bc9bd990045fb542f0ec98',
}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not sys.flags.optimize and sys.dont_write_bytecode
    assert all(os.environ.get(k) == '1' for k in
               ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'))
    out = args.output.absolute()
    assert out.is_relative_to(B) and not out.exists()
    assert not any(p.is_symlink() for p in [out, *out.parents])
    for name, digest in PINS.items():
        assert sha(F / name) == digest, name
    import numpy as np
    assert np.__version__ == '1.26.4', 'qualified numeric runtime required even for import preparation'
    sys.path.insert(0, str(F))
    spec = importlib.util.spec_from_file_location('original_teacher_import_only', F / 'accept_final_refit_capacity_teacher.py')
    acceptor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(acceptor)
    driver, refs = acceptor.modules()
    assert set(refs) == {'cache203', 'fresh', 'action', 'trajectory'}
    assert refs['fresh'].ATOL == refs['fresh'].RTOL == 1e-8
    assert refs['cache203'].ATOL == refs['cache203'].RTOL == 1e-8
    assert callable(driver.verify_sequence)
    assert callable(refs['cache203'].CacheAdmission)
    assert all(callable(refs[k].verify_database) for k in refs)
    assert 'torch' not in sys.modules
    for name, digest in PINS.items():
        assert sha(F / name) == digest
    modules = [driver, sys.modules['teacher_structure'], sys.modules['teacher_causal'], *refs.values()]
    record = {
        'at': datetime.datetime.now().astimezone().isoformat(),
        'kind': 'teacher1337_original_six_oracle_import_only_preflight',
        'entry_sha256': sha(__file__), 'python': sys.executable,
        'numpy_version': np.__version__, 'acceptor_sources': PINS,
        'loaded_modules': [{'path': str(Path(m.__file__).resolve()), 'sha256': sha(m.__file__)} for m in modules],
        'original_nested_source_freezes_checked_by_unchanged_acceptor': True,
        'original_six_oracle_imports_passed': True,
        'cache_admission_constructor_called': False,
        'database_opened': False, 'numeric_execution': False,
        'new_retry_authorized': False, 'runtime_and_storage_for_full_numeric_admitted': False,
        'teacher_targets_accepted': False, 'full46_accepted': False,
        'remote_task_modified': False,
    }
    with out.open('x') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'receipt': str(out), 'sha256': sha(out),
                      'imports_passed': True, 'numeric_execution': False}), flush=True)

if __name__ == '__main__':
    main()
