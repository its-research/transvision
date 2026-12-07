"""New source-lockable Linux child supervisor. Never executes on import.

No resource limits, GPU masks, retries, Task mutation or output deletion. A new
scientific execution requires its separate authorized outer bootstrap/admission.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

DRIVER_SHA='5adf8183ae88d825f8ddd227c40d6d7d9d87ab46fc300872328811b08d772103'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def child_command(driver,arguments,sequence,output):
    assert driver.name=='run_mixed_teacher_single_pass.py' and sha(driver)==DRIVER_SHA
    assert arguments and all(type(arg) is str for arg in arguments)
    for flag,wanted in [('--sequence',sequence),('--output',str(output))]:
        assert arguments.count(flag)==1
        index=arguments.index(flag);assert index+1<len(arguments)
        assert arguments[index+1]==wanted
    return [sys.executable,'-B',str(driver),*arguments]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--driver-directory',type=Path,required=True)
    ap.add_argument('--attempt',type=Path,required=True)
    ap.add_argument('--sequence',required=True)
    ap.add_argument('arguments',nargs=argparse.REMAINDER)
    a=ap.parse_args()
    assert platform.system()=='Linux' and not sys.flags.optimize
    assert len(a.sequence)==4 and a.sequence.isdigit()
    attempt=a.attempt.absolute();assert not attempt.exists() and attempt.parent.is_dir()
    assert not any(path.is_symlink() for path in (attempt,*attempt.parents))
    driver=a.driver_directory.absolute()/'run_mixed_teacher_single_pass.py'
    arguments=a.arguments[1:] if a.arguments[:1]==['--'] else a.arguments
    output=attempt/'sequence-output'
    command=child_command(driver,arguments,a.sequence,output)
    attempt.mkdir()
    start=utc();wall=time.monotonic();process=None;exit_code=None;failure=None
    try:
        with (attempt/'child.log').open('xb') as log:
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
            observed=utc()
            with (attempt/'child-start.json').open('x') as f:
                json.dump(dict(kind='teacher_single_pass_supervised_child_start_v1',
                    sequence_id=a.sequence,pid=process.pid,spawn_requested_at=start,
                    child_observed_at=observed,actual_driver_SHA256=DRIVER_SHA,
                    supervisor_SHA256=sha(__file__),python_executable=sys.executable,
                    automatic_retry=False),f,indent=2)
            exit_code=process.wait()
    except BaseException as error:
        failure=type(error).__name__
        # An observation error never signals/restarts a potentially live child.
        raise
    finally:
        finish=utc()
        terminal=process is not None and process.returncode is not None
        receipt=dict(kind='teacher_single_pass_supervised_child_terminal_v1',
            sequence_id=a.sequence,pid=None if process is None else process.pid,
            spawn_requested_at=start,supervisor_finished_observing_at=finish,
            supervisor_wall_seconds=time.monotonic()-wall,
            process_terminal_observed=terminal,
            exit_code=None if process is None else process.returncode,
            supervisor_observation_failure=failure,automatic_retry=False,
            actual_driver_SHA256=DRIVER_SHA,supervisor_SHA256=sha(__file__),
            driver_source_SHA_rechecked=sha(driver)==DRIVER_SHA,
            child_output_directory=str(output),
            Docker_container_terminal_state_observed=False,
            child_start_exact_instant_not_claimed=True,
            new_CPU_RAM_thread_affinity_or_GPU_limits_added=False,
            scientific_acceptance=False)
        with (attempt/'process.json').open('x') as f:json.dump(receipt,f,indent=2,allow_nan=False)
    assert terminal and exit_code==0 and receipt['driver_source_SHA_rechecked']
    print(json.dumps(dict(sequence_id=a.sequence,process_terminal_observed=True,
        exit_code=exit_code,attempt=str(attempt),scientific_acceptance=False)))

if __name__=='__main__':main()
