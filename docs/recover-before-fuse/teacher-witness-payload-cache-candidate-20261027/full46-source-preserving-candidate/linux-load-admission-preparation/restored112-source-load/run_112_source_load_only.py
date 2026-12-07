"""Restored112 route: original approved overlay and child, source loading only."""
from pathlib import Path, PurePosixPath
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback

ROOT=Path(__file__).resolve().parent
OVERLAY_SHA='9d32aa0b5cb45f41b874820cc7fc5526187c719f48ccb608ea86f7f588179c49'
BASE_SHA='b39feb297d004c178077d46e67f3d3622f9b418c4969c345de71f9caf24a28be'
CHILD_SHA='398e2377a6e7662b06b60c84d6433737a07f49e9ee40a11423302aad0edf7a28'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def save(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')

def unpack(path,destination,count):
    destination.mkdir();seen=set()
    with tarfile.open(path) as t:
        for m in t:
            n=PurePosixPath(m.name)
            assert m.isfile() and len(n.parts)==1 and n.name not in ('','.','..') and m.name not in seen
            seen.add(m.name)
            with (destination/n.name).open('xb') as f:shutil.copyfileobj(t.extractfile(m),f)
    assert len(seen)==count

def main():
    start=time.monotonic()
    assert not sys.flags.optimize and sys.platform=='linux'
    import numpy
    assert numpy.__version__=='1.26.4'
    assert sha(ROOT/'approved-load-child.py')==CHILD_SHA
    assert (ROOT/'overlay.tar.gz').stat().st_size==1687784 and sha(ROOT/'overlay.tar.gz')==OVERLAY_SHA
    assert (ROOT/'base.tar').stat().st_size==38287360 and sha(ROOT/'base.tar')==BASE_SHA
    assert shutil.disk_usage(ROOT).free>1024**3
    mem={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k,v=line.split(':',1)
        if k=='MemAvailable':mem[k]=int(v.split()[0])*1024
    assert mem['MemAvailable']>2*1024**3
    stage=ROOT/'candidate';unpack(ROOT/'overlay.tar.gz',stage,10);unpack(ROOT/'base.tar',ROOT/'base',8)
    inv=json.loads((stage/'overlay-transport-manifest.json').read_bytes());assert len(inv['input_files'])==9
    for name,pin in inv['input_files'].items():
        assert Path(name).name==name and (stage/name).stat().st_size==pin['bytes'] and sha(stage/name)==pin['sha256']
    runtime=ROOT/'base/runtime-and-references.tar.gz';assert sha(runtime)==inv['required_original_runtime_archive_sha256']
    sys.path.insert(0,str(stage));import run_mixed_teacher_numeric as d
    manifest=stage/'candidate-input-manifest.json';data=d.read_manifest(manifest,inv['candidate_input_manifest_sha256'])
    # Execute precisely the approved child after a DB-open guard. Only source
    # imports and file SHA checks are possible; no verification function called.
    guard="import sqlite3,runpy,sys\ndef deny(*a,**k):raise AssertionError('database open forbidden during source-load admission')\nsqlite3.connect=deny\nchild=sys.argv.pop(1)\nrunpy.run_path(child,run_name='__main__')\n"
    reports=[]
    for i,producer in enumerate((d.OLD,d.NEW)):
        work=ROOT/('runtime-'+str(i));expect=d.stage_frozen_runtime(runtime,work,data['source_bindings'],producer)
        assert expect==data['source_expectation_sha256_by_producer'][producer]
        child=subprocess.run([sys.executable,'-c',guard,str(ROOT/'approved-load-child.py'),str(stage),str(work),expect],capture_output=True,text=True,timeout=120)
        log=ROOT/('import-'+str(i)+'.log');log.write_text(child.stdout+child.stderr)
        assert child.returncode==0,child.stderr[-1200:]
        row=json.loads(child.stdout.strip().splitlines()[-1]);assert not row['numerical_function_called'] and not row['database_opened']
        reports.append(dict(row,producer=producer,import_log_sha256=sha(log)))
    assert sha(ROOT/'overlay.tar.gz')==OVERLAY_SHA and sha(ROOT/'base.tar')==BASE_SHA
    save(ROOT/'source-load-admission.json',{'at':datetime.datetime.now().astimezone().isoformat(),
        'kind':'Restored112_Linux_full46_candidate_source_load_only','host_route':'SSH112',
        'actual_host_entry_sha256':sha(__file__),
        'numpy':numpy.__version__,'CPU_affinity_observed':sorted(os.sched_getaffinity(0)),
        'available_RAM_bytes':mem['MemAvailable'],'work_free_bytes':shutil.disk_usage(ROOT).free,
        'no_CPU_memory_or_thread_caps_added':True,'CUDA_globally_disabled':False,'GPU_model_or_tensor_computation':False,
        'overlay_sha256':OVERLAY_SHA,'base_package_sha256':BASE_SHA,'approved_child_sha256':CHILD_SHA,
        'original_runtime_sha256':sha(runtime),'candidate_input_manifest_sha256':sha(manifest),
        'producers':reports,'source_load_passed':True,'database_open_guard_enabled':True,
        'full46_numeric_accepted':False,'teacher_modified':False,'automatic_retry':False,
        'wall_seconds':time.monotonic()-start})
    print(json.dumps({'source_load_passed':True,'producers':len(reports),'full46_numeric_accepted':False}),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        save(ROOT/'failure.json',{'traceback':traceback.format_exc(),'automatic_retry':False,'teacher_modified':False});raise
