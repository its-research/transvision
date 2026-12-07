"""One separately authorized full0087 numerical verification; never self-retry."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parent
SCOPE='teacher3407_complete_sequence0087_independent_numeric_once'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def write(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')

def process_sample(pid):
    try:
        stat=Path('/proc')/str(pid)/'stat';raw=stat.read_text();fields=raw[raw.rfind(')')+2:].split()
        ticks=os.sysconf('SC_CLK_TCK');cpu=(int(fields[11])+int(fields[12]))/ticks
        status=(stat.parent/'status').read_text().splitlines();rss=next(int(s.split()[1])*1024 for s in status if s.startswith('VmRSS:'))
        return {'PID':pid,'CPU_seconds':cpu,'RSS_bytes':rss}
    except (FileNotFoundError,StopIteration):return {'PID':pid,'sample_unavailable':True}

def main():
    assert sys.platform=='linux' and not sys.flags.optimize
    auth=json.loads((ROOT/'human-authorization.json').read_bytes())
    assert auth['approved'] is True and auth['scope']==SCOPE and auth['execution_count']==1 and auth['direct_human_reply']
    assert auth['entry_sha256']==sha(__file__) and auth['plan_sha256']==sha(ROOT/'pilot-plan.json')
    assert not (ROOT/'execution-started.json').exists()
    write(ROOT/'execution-started.json',{'at':datetime.datetime.now().astimezone().isoformat(),
          'authorization_sha256':sha(ROOT/'human-authorization.json'),'execution_count_consumed':True,
          'entry_sha256':sha(__file__),'automatic_retry':False})
    started=time.monotonic();failure=None;code=None
    try:
        plan=json.loads((ROOT/'pilot-plan.json').read_bytes());assert plan['sequence']=='0087' and plan['events']==20 and plan['labels']==17307
        for name,pin in plan['entry_files'].items():
            path=ROOT/'entry'/name;assert Path(name).name==name and path.stat().st_size==pin['bytes'] and sha(path)==pin['sha256']
        manifest=ROOT/'entry/candidate-input-manifest.json';assert sha(manifest)==plan['manifest_sha256']
        archive=ROOT/'archives'/plan['source_task']/(plan['artifact']+'.tar.gz')
        assert archive.stat().st_size==plan['archive_bytes'] and sha(archive)==plan['archive_sha256']
        runtime=Path('/frozen/base/runtime-and-references.tar.gz')
        assert sha(runtime)=='c2f672f4ffcbf1ea5705a1049695e50162e0e4501e3d7dc4f7db415d8e08e619'
        import numpy
        assert numpy.__version__=='1.26.4'
        mem={k:int(v.split()[0])*1024 for k,v in (s.split(':',1) for s in Path('/proc/meminfo').read_text().splitlines()) if k in ('MemTotal','MemAvailable')}
        assert mem['MemAvailable']>2*1024**3
        free=shutil.disk_usage(ROOT).free;assert free>plan['planned_required_free_bytes']
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        assert gpu=='GPU-68c03b8c-acc3-421c-0e7a-8da0bb9ad3fa'
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        admission={'purpose':'independent_teacher_numeric','resource_admission_passed':True,
          'input_manifest_sha256':plan['manifest_sha256'],'resource_policy':'inherit_host_no_added_caps',
          'numeric_backend':'independent_numpy_CPU','GPU_numerical_computation':False,'host_route':'SSH112','GPU_UUID':gpu,
          'Docker_image_ID':plan['image_ID'],'CPU_affinity':sorted(os.sched_getaffinity(0)),
          'thread_environment_observed':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
          'available_RAM_bytes':mem['MemAvailable'],'free_disk_bytes':free,
          'reserved_shared_disk_bytes':plan['remaining_disk_reserve_bytes'],
          'CPU_cgroup_observed':Path('/sys/fs/cgroup/cpu.max').read_text().strip() if Path('/sys/fs/cgroup/cpu.max').exists() else None,
          'memory_cgroup_observed':Path('/sys/fs/cgroup/memory.max').read_text().strip() if Path('/sys/fs/cgroup/memory.max').exists() else None,
          'no_CPU_memory_or_thread_caps_added':True,'formal_resource_benchmark':False}
        write(ROOT/'resource-admission.json',admission)
        args=[sys.executable,'-u',str(ROOT/'entry/run_mixed_teacher_numeric.py'),'--manifest',str(manifest),
              '--manifest-sha256',plan['manifest_sha256'],'--sequence','0087','--runtime-package',str(runtime),
              '--reference-bundle','/frozen/runtime-0/references','--output',str(ROOT/'output'),
              '--resource-admission',str(ROOT/'resource-admission.json'),
              '--resource-admission-sha256',sha(ROOT/'resource-admission.json'),'--archive-root',str(ROOT/'archives')]
        write(ROOT/'command-and-sources.json',{'command':args,'entry_sha256':sha(__file__),
              'driver_sha256':sha(ROOT/'entry/run_mixed_teacher_numeric.py'),'plan_sha256':sha(ROOT/'pilot-plan.json')})
        with (ROOT/'numeric.log').open('x') as log:
            child=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy())
            print(json.dumps({'phase':'independent_numeric_started','sequence':'0087','PID':child.pid}),flush=True)
            while True:
                try:code=child.wait(timeout=30);break
                except subprocess.TimeoutExpired:
                    print(json.dumps(dict(phase='independent_numeric_running',sequence='0087',
                          wall_seconds=time.monotonic()-started,**process_sample(child.pid))),flush=True)
        assert code==0,'Frozen independent sequence verification failed; preserved, no automatic retry'
        report=ROOT/'output/independent-targets.json';r=json.loads(report.read_bytes())
        assert r['sequence_id']=='0087' and r['source_task']==plan['source_task']
        assert r['manifest_sha256']==plan['manifest_sha256'] and r['archive_sha256']==plan['archive_sha256']
        assert r['driver_sha256']==plan['entry_files']['run_mixed_teacher_numeric.py']['sha256']
        assert r['numeric']['events']==r['trajectory']['events']==20
        assert r['numeric']['labels']==r['trajectory']['labels']==17307
        assert r['numeric']['atol']==r['numeric']['rtol']==r['trajectory']['atol']==r['trajectory']['rtol']==1e-8
        assert r['original_factors'] and r['full46_teacher_accepted'] is False
        assert sha(archive)==plan['archive_sha256']
        write(ROOT/'result-summary.json',{'at':datetime.datetime.now().astimezone().isoformat(),'sequence':'0087',
             'complete_sequence_numeric_checks_passed':True,'events':20,'labels':17307,
             'report_sha256':sha(report),'wall_seconds':time.monotonic()-started,
             'source_archive_unchanged':True,'full46_teacher_accepted':False,'teacher_changed':False,'automatic_retry':False})
        print(json.dumps({'phase':'single_complete_sequence_passed','sequence':'0087','events':20,'labels':17307}),flush=True)
    except BaseException:
        failure=traceback.format_exc();write(ROOT/'failure.json',{'traceback':failure,'automatic_retry':False,'source_data_deleted':False});raise
    finally:
        write(ROOT/'terminal.json',{'at':datetime.datetime.now().astimezone().isoformat(),'numeric_exit_code':code,
              'failure':failure,'wall_seconds':time.monotonic()-started,'automatic_retry':False,'full46_accepted':False})

if __name__=='__main__':main()
