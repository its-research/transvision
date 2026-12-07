"""Bound only this diagnostic child. Never signals the observed target task."""
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import threading


class DiagnosticChildFailure(RuntimeError):
    def __init__(self,returncode,stderr):
        super().__init__('read-only diagnostic child did not establish a usable observation')
        self.returncode=returncode
        self.stderr_sha256=hashlib.sha256(stderr).hexdigest()
        self.safe_reason=('proc_permission_denied' if b'PermissionError' in stderr else
            'target_namespace_hostname_refused' if b'target PID namespace hostname differs' in stderr else
            'target_task_identity_unproven' if b'no readable process binds' in stderr else
            'bounded_diagnostic_child_failed')


def run(request,source):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ['NVIDIA_VISIBLE_DEVICES']='void'
    cg=Path('/sys/fs/cgroup')
    assert (cg/'memory.max').read_text().strip()==str(2*1024**3)
    assert (cg/'memory.swap.max').read_text().strip()=='0'
    quota,period=map(int,(cg/'cpu.max').read_text().split());assert quota==period
    child_source='''import os,ctypes,signal
parent=EXPECTED_PARENT
libc=ctypes.CDLL(None,use_errno=True)
if libc.prctl(1,signal.SIGKILL,0,0,0)!=0:raise OSError('diagnostic parent-death guard unavailable')
if os.getppid()!=parent:raise RuntimeError('diagnostic parent already exited')
exec(compile(SOURCE,'readonly_pid_namespace_probe','exec'))
'''.replace('EXPECTED_PARENT',str(os.getpid())).replace('SOURCE',repr(source))
    process=subprocess.Popen([sys.executable,'-c',child_source],stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    finished=threading.Event()
    def watchdog():
        if not finished.wait(40):os._exit(124)
    threading.Thread(target=watchdog,daemon=True).start()
    try:
        try:
            stdout,stderr=process.communicate(json.dumps(request).encode(),timeout=30)
        except subprocess.TimeoutExpired:
            # This PID is our unreaped direct child, never a target PID.
            process.kill();process.communicate(timeout=5)
            raise TimeoutError('owned diagnostic child exceeded30seconds')
        if len(stdout)>64*1024 or len(stderr)>16*1024:raise ValueError('bounded diagnostic output exceeded')
        if process.returncode:
            # Do not emit arbitrary environment/command text through exceptions.
            raise DiagnosticChildFailure(process.returncode,stderr)
        result=json.loads(stdout)
        result.update(diagnostic_CPU_quota=1,diagnostic_RAM_bytes=2*1024**3,
            diagnostic_swap_bytes=0,diagnostic_CUDA_disabled=True,
            diagnostic_child_deadline_seconds=30,diagnostic_parent_deadline_seconds=40)
        return result
    finally:
        finished.set()
