"""Read-only process observation; no ptrace, signals or command-line export.

The launcher must admit a matching target container PID namespace separately.
Task identity is verified through environment equality, without exporting any
environment entries. This module never signals any process.
"""
import json
import os
from pathlib import Path
import re
import time

MAX_PROCESSES=32
MAX_THREADS=8
MAX_OUTPUT=64*1024
MAX_SCANNED=256


def read_limited(path,limit):
    with Path(path).open('rb') as stream:
        data=stream.read(limit+1)
    if len(data)>limit:raise ValueError('bounded proc read exceeded')
    return data


def task_matches(raw,expected):
    # No environment content is returned or included in errors.
    pairs=dict(x.split(b'=',1) for x in raw.split(b'\0') if b'=' in x)
    return any(pairs.get(key)==expected.encode() for key in (b'CLEARML_TASK_ID',b'TRAINS_TASK_ID'))


def sample(expected,*,proc_root=Path('/proc'),exclude=()):
    rows=[];matched=0;inaccessible=0
    candidates=sorted((p for p in proc_root.iterdir() if p.name.isdigit()),key=lambda p:int(p.name))
    for path in candidates[:MAX_SCANNED]:
        if int(path.name) in exclude:continue
        try:
            env=read_limited(path/'environ',64*1024)
            if not task_matches(env,expected):continue
            matched+=1
            if len(rows)>=MAX_PROCESSES:continue
            raw=read_limited(path/'stat',8192).decode()
            fields=raw.rsplit(') ',1)[1].split()
            row={'PID':int(path.name),'PPID':int(fields[1]),'state':fields[0],
                'utime_ticks':int(fields[11]),'stime_ticks':int(fields[12]),
                'start_time_ticks':int(fields[19]),'threads':int(fields[17]),'RSS_pages':int(fields[21])}
            comm=read_limited(path/'comm',256).decode(errors='replace').strip()
            row['comm']=comm[:128]
            pairs=dict(x.split(b'=',1) for x in env.split(b'\0') if b'=' in x)
            selectors={}
            for key in (b'RANK',b'LOCAL_RANK',b'CUDA_VISIBLE_DEVICES'):
                value=pairs.get(key,b'').decode(errors='replace')
                if value and len(value)<=64 and re.fullmatch('[0-9, -]+',value):
                    selectors[key.decode()]=value
            row['rank_selector_labels']=selectors
            try:row['wchan']=read_limited(path/'wchan',256).decode().strip()
            except (OSError,ValueError):row['wchan']=None
            try:
                pairs=[line.split(':',1) for line in read_limited(path/'io',4096).decode().splitlines()]
                row['io']={k:int(v.strip()) for k,v in pairs if k in ('read_bytes','write_bytes','rchar','wchar')}
            except (OSError,ValueError):row['io']=None
            thread_paths=sorted((path/'task').iterdir(),key=lambda p:int(p.name))
            threads=[]
            for thread in thread_paths[:MAX_THREADS]:
                try:wait=read_limited(thread/'wchan',256).decode().strip()
                except (OSError,ValueError):wait=None
                threads.append({'TID':int(thread.name),'wchan':wait})
            row['thread_wait_samples']=threads
            row['thread_sample_truncated']=len(thread_paths)>MAX_THREADS
            rows.append(row)
        except (OSError,ValueError,IndexError):inaccessible+=1
    return {'observed_at_unix':time.time(),'processes':rows,'matching_process_count':matched,
        'process_sample_truncated':matched>MAX_PROCESSES,'process_scan_truncated':len(candidates)>MAX_SCANNED,
        'inaccessible_or_raced_entries':inaccessible}


def probe(request,*,proc_root=Path('/proc'),sleep=time.sleep):
    task=request['target_task_id'];hostname=request['target_container_hostname']
    if not re.fullmatch('[a-f0-9]{32}',task) or not re.fullmatch('[a-f0-9]{12}',hostname):
        raise ValueError('exact task and reported container hostname required')
    actual=read_limited(proc_root/'1/root/etc/hostname',256).decode().strip()
    if actual!=hostname:raise ValueError('target PID namespace hostname differs; no process environment scanned')
    first=sample(task,proc_root=proc_root,exclude=(os.getpid(),os.getppid()))
    if first['matching_process_count']==0:
        raise ValueError('no readable process binds the expected task; no target identity proof')
    sleep(5)
    second=sample(task,proc_root=proc_root,exclude=(os.getpid(),os.getppid()))
    out={'kind':'bounded_readonly_task_PID_namespace_observation_candidate_v1',
        'target_task_id':task,'reported_container_hostname':hostname,
        'namespace_hostname_equal':True,'environment_values_exported':False,'command_lines_exported':False,
        'samples':[first,second],'original_task_signalled':False,'original_task_files_written':False,
        'ptrace_used':False,'scientific_acceptance':False}
    raw=json.dumps(out,allow_nan=False).encode()
    if len(raw)>MAX_OUTPUT:raise ValueError('diagnostic output exceeds cap; preserve task and report no proof')
    return out


if __name__=='__main__':
    import sys
    request=json.loads(sys.stdin.read(4096))
    print(json.dumps(probe(request),allow_nan=False),flush=True)
