"""Small synthetic idle-wait control, never an experiment or live-task change."""
from pathlib import Path
import argparse
import ctypes
import datetime
import hashlib
import json
import os
import resource
import sqlite3
import subprocess
import sys
import time

P = Path(__file__).resolve().parent
PYTHON = Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/native-loader-macos-venv/bin/python')
SITE = PYTHON.parent.parent / 'lib/python3.12/site-packages'
LIBRARIES = [(SITE/'numpy/.dylibs/libopenblas64_.0.dylib', 'openblas_get_num_threads64_'),
             (SITE/'scipy/.dylibs/libopenblas.0.dylib', 'openblas_get_num_threads')]
THREAD_ENV = ('OPENBLAS_NUM_THREADS', 'OPENBLAS_DEFAULT_NUM_THREADS', 'GOTO_NUM_THREADS',
              'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')


def cpu():
    v = resource.getrusage(resource.RUSAGE_SELF)
    return v.ru_utime + v.ru_stime


def arm():
    import numpy as np
    from scipy.linalg.blas import dgemm
    libraries = []
    for path, symbol in LIBRARIES:
        lib = ctypes.CDLL(str(path))
        getter = getattr(lib, symbol)
        getter.argtypes = []
        getter.restype = ctypes.c_int
        libraries.append({'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                          'default_threads': getter()})
    rng = np.random.default_rng(1337)
    a, b = rng.normal(size=(512,512)), rng.normal(size=(512,512))
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE x(k INTEGER PRIMARY KEY, v TEXT)')
    db.executemany('INSERT INTO x VALUES(?,?)', [(i,json.dumps([i,i+1,i+2])) for i in range(256)])
    digest, answer, steps = hashlib.sha256(), 0, []
    start, initial = time.perf_counter(), cpu()
    for cycle in range(4):
        w, c = time.perf_counter(), cpu()
        for matrix in (a @ b, dgemm(1.,a,b)):
            assert np.isfinite(matrix).all()
            digest.update(matrix.tobytes(order='C'))
        matrix_wall, matrix_cpu = time.perf_counter()-w, cpu()-c
        w, c = time.perf_counter(), cpu()
        for i in range(12000):
            row = db.execute('SELECT v FROM x WHERE k=?',(i%256,)).fetchone()
            answer += sum(json.loads(row[0]))
        steps.append({'cycle':cycle,'matrix_wall':matrix_wall,'matrix_CPU':matrix_cpu,
                      'SQL_JSON_wall':time.perf_counter()-w,'SQL_JSON_CPU':cpu()-c})
    digest.update(str(answer).encode())
    result = {'wall_seconds':time.perf_counter()-start,'CPU_seconds':cpu()-initial,
              'steps':steps,'result_sha256':digest.hexdigest(),'integer_answer':answer,
              'idle_wait_env':os.environ.get('OPENBLAS_THREAD_TIMEOUT'),
              'thread_env':{k:os.environ.get(k) for k in THREAD_ENV},'libraries':libraries,
              'GPU_env':{k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES')},
              'synthetic_only':True,'original_experiment_input_used':False}
    print(json.dumps(result),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',action='store_true');args=ap.parse_args()
    if args.arm:
        arm();return
    assert os.environ.get('OPENBLAS_THREAD_TIMEOUT') is None
    folder=P/('blas-idle-wait-control-'+datetime.datetime.now().strftime('%Y%m%dT%H%M%S'))
    folder.mkdir()
    observations=[]
    for name in ('inherited','idle_wait_4'):
        env=dict(os.environ)
        if name=='idle_wait_4':env['OPENBLAS_THREAD_TIMEOUT']='4'
        before=time.perf_counter()
        with (folder/(name+'.stdout.json')).open('xb') as out, (folder/(name+'.stderr.log')).open('xb') as err:
            child=subprocess.Popen([str(PYTHON),'-B','-u',str(Path(__file__).resolve()),'--arm'],env=env,stdout=out,stderr=err)
            code=child.wait()
        dispatch={'name':name,'PID':child.pid,'exit_code':code,'process_wall_seconds':time.perf_counter()-before,
                  'new_CPU_RAM_thread_affinity_limits':False,'GPU_mask_added':False}
        (folder/(name+'.exit.json')).write_text(json.dumps(dispatch,indent=2)+'\n')
        assert code==0, 'Synthetic control failed; preserve output, do not claim qualification'
        observations.append(json.loads((folder/(name+'.stdout.json')).read_bytes()))
    baseline,candidate=observations
    consistent = baseline['result_sha256']==candidate['result_sha256']
    assert baseline['thread_env']==candidate['thread_env']
    assert baseline['GPU_env']==candidate['GPU_env']
    assert baseline['libraries']==candidate['libraries']
    summary={'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'baseline':baseline,'candidate':candidate,'byte_equal_results':consistent,
             'same_libraries_and_default_thread_counts':True,'thread_count_caps_added':False,
             'original_numeric_function_or_tolerances_changed':False,'existing_jobs_changed':False,
             'synthetic_only':True,'nonisolated_single_pair':True,'formal_cost_comparison':False,
             'full_sequence_optimization_qualified':False,'full_A_K_complete':False,
             'upstream_source':'https://raw.githubusercontent.com/OpenMathLib/OpenBLAS/v0.3.23/driver/others/blas_server.c'}
    path=folder/'comparison.json';path.write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'output':str(path),'byte_equal_results':consistent,
         'default_threads':[v['default_threads'] for v in baseline['libraries']],
         'baseline_wall':baseline['wall_seconds'],'candidate_wall':candidate['wall_seconds'],
         'baseline_CPU':baseline['CPU_seconds'],'candidate_CPU':candidate['CPU_seconds'],
         'full_sequence_qualification':False}),flush=True)


if __name__=='__main__':
    main()
