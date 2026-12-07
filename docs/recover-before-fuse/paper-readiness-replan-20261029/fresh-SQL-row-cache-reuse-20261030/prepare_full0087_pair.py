"""Bind existing qualified0087 input bytes; do not run numerical control."""
from pathlib import Path
import json
import importlib.metadata
import os
import sys
import scoped_row_cache as c

P = Path(__file__).resolve().parent
OLD = P.parent / 'priority-source-aware-transition/first0087-original-five-scopes-20261029T170831'


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=c.sha(path))


def main():
    assert c.sha(OLD / 'complete-five-scope-readback.json') == '59fc318143ac415df6d9320236cb833334974faabbe8d66802dc64de26f2614e'
    original = json.loads((OLD / 'complete-five-scope-readback.json').read_bytes())
    assert original['kind'] == 'teacher3407_single_sequence_five_scope_complete_readback_v1'
    assert original['sequence_id'] == '0087'
    assert original['five_scopes_completed_in_original_order'] is True
    assert original['original_semantic_ATOL_RTOL'] == [1e-8, 1e-8]
    report = json.loads((OLD / 'fresh_state.json').read_bytes())
    assert c.sha(OLD / 'fresh_state.json') == 'f9e5dbababab0df1bfcb1d86290eb5302aebf275b0f1dbf2710652449c979c65'
    sources = dict(database=ref(OLD / 'original-0087.sqlite'),
                   oracle=ref('/Volumes/Data/test/recover-before-fuse/source-freezes/rbf-independent-fresh-branch-state-v3-normalized-admission-20261001/oracle.py'),
                   scoped_cache=ref(P / 'scoped_row_cache.py'), reused_cache_source=ref(c.LEGACY),
                   original_five_scope_receipt=ref(OLD / 'complete-five-scope-readback.json'),
                   historical_report=ref(OLD / 'fresh_state.json'),
                   pair_entry=ref(P / 'full0087_pair_once.py'),
                   reader=ref(P / 'read_full0087_pair.py'), preparation_entry=ref(__file__))
    assert sources['database']['sha256'] == report['database_sha256'] == '6fa8f386718155f26b7f5e1605633bd9f62cd7cd851285bbdc90830921ec04f9'
    assert sources['database']['bytes'] == 104509440
    assert sources['oracle']['sha256'] == c.ORIGINAL_SHA
    assert sources['reused_cache_source']['sha256'] == c.LEGACY_SHA
    expected = dict(sequence='0087', states=2773, events=20, predictions=1261)
    assert all(report[k] == v for k, v in expected.items())
    assert report['atol'] == report['rtol'] == 1e-8
    blas = Path(sys.prefix) / 'lib/python3.12/site-packages/numpy/.dylibs/libopenblas64_.0.dylib'
    sources['numpy_BLAS'] = ref(blas)
    assert sources['numpy_BLAS']['sha256'] == 'dde2b735d01caa531885115ea853b5a4172b935167b95a1acb2a10243e0d97e7'
    names = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'OPENBLAS_THREAD_TIMEOUT', 'CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES')
    runtime = dict(executable=sys.executable, version=sys.version,
                   numpy_version=importlib.metadata.version('numpy'),
                   NumPy_BLAS_getter='openblas_get_num_threads64_',
                   inherited_selected_environment={k: os.environ.get(k) for k in names})
    value = dict(kind='full0087_fresh_SQL_pair_preparation_v1', sources=sources, runtime=runtime,
                 expected=expected, ATOL_RTOL=[1e-8, 1e-8],
                 all_source_and_input_bytes_SHA_read_back=True,
                 original_numeric_or_real_control_executed=False,
                 existing_jobs_modified=False, new_resource_limits_or_GPU_masks=False,
                 scope='one original and one raw-row-cache original verify_database call; all states and chosen outputs',
                 no_target_or_trajectory_rerun=True, historical_max_error_not_added_gate=True,
                 scientific_acceptance=False, automatic_retry=False)
    path = P / 'full0087-pair-preparation.json'
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(path=str(path), sha256=c.sha(path), expected=expected, real_control_started=False)))


if __name__ == '__main__':
    main()
