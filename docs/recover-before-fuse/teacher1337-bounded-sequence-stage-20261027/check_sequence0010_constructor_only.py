"""Run original cache/checkpoint metadata gates, never a teacher numeric oracle.

No database is opened; CacheAdmission.frame and verify_sequence are not called.
Reuses the previously accepted model forward evidence without recomputing it.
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
P = Path(__file__).resolve().parent
RANK = B / 'teacher1337-original-rank-transport-20261027/rank6'
IMPORT_PROOF = RANK / 'original-six-oracle-import-only-readback.json'
IMPORT_PROOF_SHA = 'd591270708df83eac890ac8037c46a849b76eee699e09683db3843d1110f2570'
SCOPE_PROOF = RANK / 'sequence0010-raw-database-schedule-readback.json'
SCOPE_PROOF_SHA = '836ff0efd5b8dc53834ed2f7fad67f477233a00ed3971232724694f96a0e65ee'
PLAN = RANK / 'sequence0010-staged/plan.json'
PLAN_SHA = '6bd3f6f0b1b8fc0fd96a3a03d833dd6d9dbf4ed2622b3ec9941595eb9907f10d'
CHECKPOINT = B / 'artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004/seed1337/checkpoint'
CHECKPOINT_SHA = 'ac5d41d918ff20d4779e3bbcdac37b203bcbfa9c779c53b8b67f222f98fe8dc4'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()

def main():
    assert not sys.flags.optimize and sys.dont_write_bytecode
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.absolute()
    assert out.is_relative_to(B) and not out.exists()
    assert not any(p.is_symlink() for p in [out, *out.parents])
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        assert os.environ.get(key) == '1'
    assert sha(IMPORT_PROOF) == IMPORT_PROOF_SHA and sha(SCOPE_PROOF) == SCOPE_PROOF_SHA
    proof = json.loads(IMPORT_PROOF.read_bytes())
    entry = P / 'check_original_oracle_imports_only.py'
    assert sha(entry) == proof['entry_sha256']
    spec = importlib.util.spec_from_file_location('teacher1337_import_gate_definitions', entry)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    for name, digest in helper.PINS.items():
        assert sha(helper.F / name) == digest
    import numpy as np
    assert np.__version__ == '1.26.4'
    sys.path.insert(0, str(helper.F))
    spec = importlib.util.spec_from_file_location('original_teacher_constructor_only', helper.F / 'accept_final_refit_capacity_teacher.py')
    acceptor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(acceptor)
    driver, refs = acceptor.modules()
    assert sha(PLAN) == PLAN_SHA and sha(CHECKPOINT) == CHECKPOINT_SHA
    plan = json.loads(PLAN.read_bytes())
    admission = refs['cache203'].CacheAdmission(1337, CHECKPOINT)
    assert admission.binding['seed'] == plan['model_binding']['seed'] == 1337
    assert admission.binding['checkpoint_sha256'] == CHECKPOINT_SHA == plan['model_binding']['checkpoint_sha256']
    assert admission.binding['final_model_sha256'] == plan['model_binding']['model_sha256']
    assert admission.binding['cache_manifest_sha256'] == plan['cache_sha256']
    events = admission.events['0010']
    assert len(events) == plan['expected_events'] == 124
    assert plan['expected_sequences'] == ['0010']
    assert hashlib.sha256(refs['cache203'].canonical(events)).hexdigest() == plan['events_sha256']
    assert len(admission.frames) == 16338
    assert len(admission.events) == 46 and sum(map(len, admission.events.values())) == 7445
    assert not admission.memo and 'torch' not in sys.modules
    assert sha(PLAN) == PLAN_SHA and sha(CHECKPOINT) == CHECKPOINT_SHA
    for name, digest in helper.PINS.items():
        assert sha(helper.F / name) == digest
    record = {
        'at': datetime.datetime.now().astimezone().isoformat(),
        'kind': 'teacher1337_original0010_cache_model_constructor_metadata_gate_only',
        'entry_sha256': sha(__file__), 'original_import_proof_sha256': IMPORT_PROOF_SHA,
        'raw_database_scope_proof_sha256': SCOPE_PROOF_SHA,
        'checkpoint': str(CHECKPOINT), 'checkpoint_sha256': CHECKPOINT_SHA,
        'production_plan_sha256': PLAN_SHA,
        'original_constructor_binding': admission.binding,
        'original_cache_complete_sequences': len(admission.events),
        'original_cache_complete_events': sum(map(len, admission.events.values())),
        'original_metadata_frames': len(admission.frames),
        'sequence0010_original_events': len(events),
        'frozen_constructor_metadata_gates_passed': True,
        'existing_independent_model_forward_evidence_reused': True,
        'new_model_forward_executed': False, 'cache_frame_reconstruction_called': False,
        'database_opened': False, 'teacher_numeric_oracles_executed': False,
        'teacher_targets_accepted': False, 'full46_accepted': False,
        'new_retry_authorized': False, 'full_numeric_runtime_and_storage_admitted': False,
        'remote_task_modified': False, 'source_data_deleted': False,
    }
    with out.open('x') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'receipt': str(out), 'sha256': sha(out),
                      'constructor_metadata_gates_passed': True,
                      'teacher_numeric_oracles_executed': False}), flush=True)

if __name__ == '__main__':
    main()
