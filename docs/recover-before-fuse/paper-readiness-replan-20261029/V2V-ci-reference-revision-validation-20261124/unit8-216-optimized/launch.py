"""Start one stage of the pair in 216's frozen read-only runtime."""
import os
from pathlib import Path
import socket
import subprocess
import sys

base=Path(__file__).resolve().parent.parent
fs=base.parent/'teacher2027-independent/runtime-admission/unpack-e5b249d9-first/bundle/rootfs'
phase=sys.argv[1]
assert phase in ('admit','run') and socket.gethostname()=='lbin-LEGION-REN7000K-26IOB'
subprocess.run(['mountpoint','-q','/run/media/lbin/data'],check=True)
cmd=['bwrap','--unshare-all','--die-with-parent']
for item in fs.iterdir():
    if item.name in {'dev','proc','tmp','run','Volumes','result','inputs','clearml_agent_cache'}:
        continue
    cmd+=['--symlink',os.readlink(item),'/'+item.name] if item.is_symlink() else ['--ro-bind',str(item),'/'+item.name]
cmd+=['--ro-bind',str(base/'inputs'),'/inputs','--bind',str(base/'cache'),'/clearml_agent_cache','--bind',str(base/'result'),'/result','--dev','/dev','--proc','/proc','--tmpfs','/tmp','--tmpfs','/run','--remount-ro','/','--clearenv']
for k,v in dict(PATH='/usr/bin:/bin',HOME='/tmp',CLEARML_WORKER_ID='ssh216:'+socket.gethostname(),CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1').items():
    cmd+=['--setenv',k,v]
cmd+=['--chdir','/result','/usr/bin/python3.12','-Bu','/inputs/run.py',phase]
with (base/'result'/(phase+'.log')).open('xb') as log:
    code=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
with (base/'result'/(phase+'.exit')).open('x') as f:
    print(code,file=f)
sys.exit(code)
