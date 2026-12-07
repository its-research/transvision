"""Cooperative forest/teacher storage serialization; sticky on uncertain exit.

All participating supervisors must use the same slot. This does not admit CPU,
RAM, disk or legacy processes: callers must freshly verify those under the lock.
An orphan active.json requires independent exact-container reconciliation.
"""
import contextlib
import fcntl
import json
import os
from pathlib import Path
import stat
import time

def syncdir(root):
    fd=os.open(root,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

@contextlib.contextmanager
def lease(slot, *, attempt, container_name):
    slot=Path(slot).absolute()
    if slot.resolve()!=slot or not slot.is_dir():raise ValueError('real existing slot required')
    fd=os.open(slot/'lease.lock',os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):raise ValueError('regular lock required')
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        marker=slot/'active.json'
        if marker.exists() or marker.is_symlink():raise RuntimeError('prior occupancy requires reconciliation')
        record={'attempt':str(attempt),'container_name':container_name,'supervisor_pid':os.getpid(),'started_at':time.time()}
        with marker.open('x') as out:
            json.dump(record,out);out.flush();os.fsync(out.fileno())
        syncdir(slot)
        state={'terminal_container_confirmed':False}
        yield state
        # Only the caller's fresh exact Docker inspection can set this.
        if state['terminal_container_confirmed'] is not True:
            raise RuntimeError('container terminal state unproven; retain occupancy')
        terminal=slot/('released-'+str(time.time_ns())+'.json')
        with terminal.open('x') as out:
            json.dump({**record,'released_at':time.time(),'terminal_container_confirmed':True},out)
            out.flush();os.fsync(out.fileno())
        syncdir(slot)
        marker.unlink();syncdir(slot)
    finally:
        os.close(fd)
