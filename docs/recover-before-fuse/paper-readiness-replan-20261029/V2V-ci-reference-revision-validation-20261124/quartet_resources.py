"""Bound concurrency with the container's CPU and memory headroom."""
import os
import json
from pathlib import Path
import resource
import sys


GIB = 1024**3


def resources(proc=Path('/proc')):
    cpus=len(os.sched_getaffinity(0))
    available=int(next(s.split()[1] for s in (proc/'meminfo').read_text().splitlines()
                       if s.startswith('MemAvailable:')))*1024
    controls={}
    for line in (proc/'self/cgroup').read_text().splitlines():
        _,names,group=line.split(':',2)
        for name in names.split(','):
            controls[name]=Path(group)
    for line in (proc/'self/mountinfo').read_text().splitlines():
        before,after=line.split(' - ',1)
        fs,_,options=after.split()[:3]
        if fs not in ('cgroup','cgroup2'):
            continue
        fields=before.split()
        mount=Path(fields[4])
        root=Path(fields[3])
        names=('',) if fs=='cgroup2' else set(options.split(',')) & {'cpu','memory'}
        for name in names:
            if name not in controls:
                continue
            group=controls[name]
            # A cgroup namespace can expose the process's own group at its root.
            leaf=mount/group.relative_to(root) if group.is_relative_to(root) and '..' not in group.parts else mount
            if not leaf.is_dir():
                leaf=mount
            while True:
                mem,usage=('memory.max','memory.current') if fs=='cgroup2' else ('memory.limit_in_bytes','memory.usage_in_bytes')
                if (leaf/mem).is_file() and (leaf/usage).is_file():
                    cap=(leaf/mem).read_text().strip()
                    if cap!='max':
                        available=min(available,int(cap)-int((leaf/usage).read_text()))
                if (leaf/'cpu.max').is_file():
                    quota,period=(leaf/'cpu.max').read_text().split()
                    if quota!='max':
                        cpus=min(cpus,int(quota)//int(period))
                elif (leaf/'cpu.cfs_quota_us').is_file():
                    quota=int((leaf/'cpu.cfs_quota_us').read_text())
                    if quota>0:
                        cpus=min(cpus,quota//int((leaf/'cpu.cfs_period_us').read_text()))
                if leaf==mount:
                    break
                leaf=leaf.parent
    return cpus,available


def plan(cpus,available,peak_bytes):
    if cpus<16:
        raise ValueError(f'Four units require at least 16 available CPU slots, found {cpus}')
    # Keep headroom for the host, the ClearML agent, page cache and other jobs.
    unit_bytes=min(available*3//4,available-4*GIB)//4
    # 16 ranks plus the driver, a manager, the resource tracker and launcher.
    rank_bytes=unit_bytes//20
    # The measured watermark is an admission estimate. RLIMIT_AS enforces the
    # ceiling independently on every worker, including work after the sample.
    required=peak_bytes*5//4+64*1024**2
    if rank_bytes<required or unit_bytes<6*GIB:
        raise ValueError(f'Insufficient memory for four concurrent units of 16 processes: {rank_bytes=} {required=}')
    return dict(cpus=cpus,available=available,unit_bytes=unit_bytes,rank_bytes=rank_bytes,
                semantic_groups=(('structure','causal','conditional_action_search'),) if unit_bytes>=16*GIB
                else (('structure',),('causal','conditional_action_search')))


def apply_limit(limit):
    old,hard=resource.getrlimit(resource.RLIMIT_AS)
    bounds=[int(limit)]+[n for n in (old,hard) if n!=resource.RLIM_INFINITY]
    value=min(bounds)
    resource.setrlimit(resource.RLIMIT_AS,(value,value))


def report_process(pid, unit, stage, stop):
    """Emit process-level resource use independently of scientific step counters."""
    status = Path('/proc')/str(pid)/'status'
    while not stop.wait(30):
        try:
            values = {key: int(value.split()[0]) for key,value in
                      (line.split(':',1) for line in status.read_text().splitlines())
                      if key in ('VmRSS','VmHWM','VmSize','Threads')}
        except (FileNotFoundError,ProcessLookupError):
            return
        print('QUARTET_PROCESS_RESOURCES', json.dumps(dict(unit=unit,stage=stage,pid=pid,**values)), flush=True)


if __name__=='__main__':
    amount,program,*args=sys.argv[1:]
    apply_limit(int(amount))
    os.execv(sys.executable,[sys.executable,'-Bu',program,*args])
