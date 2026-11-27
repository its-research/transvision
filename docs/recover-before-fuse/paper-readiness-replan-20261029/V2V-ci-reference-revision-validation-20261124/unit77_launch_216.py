"""Run a unit-77 acceptance stage in the same frozen 216 runtime."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys

BASE=Path(__file__).resolve().parents[1]
DATA=BASE.parent
SOURCE=DATA/'V2V-unit77'
FRESH=SOURCE/'unit77-bounded-steps-cpu8-cgroup-production-once'
FS=DATA/'teacher2027-independent/runtime-admission/unpack-e5b249d9-first/bundle/rootfs'
AUTH=Path('/Volumes/Data/test/recover-before-fuse')
CONTROL_RELATIVE=Path('V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/nominal-path-fix/collected-20261026T102258/complete-unit-0000/replay/sequence-0.sqlite')


def run(stage):
    assert stage in ('index','charges','ci','join')
    for d in ('cache','result','authority'):
        (BASE/d).mkdir(exist_ok=True)
    (BASE/'authority'/CONTROL_RELATIVE.parent).mkdir(parents=True,exist_ok=True)
    cmd=['bwrap','--unshare-all','--die-with-parent']
    mounts={'/inputs':BASE/'inputs','/registered':SOURCE/'inputs','/fresh77':FRESH,
            '/prior-roundoff':DATA/'V2V-roundoff-53-75-78-216/inputs','/production-db.sqlite':SOURCE/'input-inspection-once/original.sqlite',
            '/qualification77':SOURCE/'unit0-compare-corrected-once'}
    for item in sorted(FS.iterdir()):
        if item.name in {'dev','proc','tmp','run','Volumes','result','clearml_agent_cache'} or '/'+item.name in mounts:continue
        cmd+=['--symlink',os.readlink(item),'/'+item.name] if item.is_symlink() else ['--ro-bind',str(item),'/'+item.name]
    for target,real in mounts.items():cmd+=['--ro-bind',str(real),target]
    cmd+=['--bind',str(BASE/'authority'),str(AUTH),'--ro-bind',str(SOURCE/'unit0-historical-source-once/sequence-0.sqlite'),str(AUTH/CONTROL_RELATIVE),
          '--bind',str(BASE/'result'),'/result','--bind',str(BASE/'cache'),'/clearml_agent_cache','--dev','/dev','--proc','/proc','--tmpfs','/tmp','--tmpfs','/run','--remount-ro','/','--clearenv']
    for k,v in dict(PATH='/usr/bin:/bin',HOME='/tmp',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1').items():cmd+=['--setenv',k,v]
    entry='unit77_join_216.py' if stage=='join' else 'unit77_revision_216.py'
    cmd+=['--chdir','/result','/usr/bin/python3.12','-Bu','/inputs/'+entry,stage]
    with (BASE/(stage+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        subprocess.run(cmd,check=True)


if __name__=='__main__':run(sys.argv[1])
