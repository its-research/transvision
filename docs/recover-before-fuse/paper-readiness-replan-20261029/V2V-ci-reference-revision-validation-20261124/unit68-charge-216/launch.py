"""Extract only the pinned database member, then run the frozen CPU environment."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tarfile

BASE=Path(__file__).resolve().parents[1]
I=BASE/'inputs'
C=BASE/'cache'
OUT=BASE/'result'
FS=BASE.parent/'teacher2027-independent/runtime-admission/unpack-e5b249d9-first/bundle/rootfs'


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    stage=json.loads((I/'stage.json').read_bytes())
    assert socket.gethostname()==stage['host'] and os.path.ismount('/run/media/lbin/data')
    assert all(sha(I/k)==v for k,v in stage['files'].items())
    spec=json.loads((I/'unit68.json').read_bytes())
    arc=I/'production.tar.gz'
    assert arc.stat().st_size==spec['archive']['bytes'] and sha(arc)==spec['archive']['sha256']
    pin=spec['database']
    database=C/'original.sqlite'
    if not database.exists():
        tmp=C/'database.extracted-partial'
        with tarfile.open(arc,'r|gz') as tar:
            found=False
            for m in tar:
                if m.name!=pin['member']:continue
                assert not found and m.isfile() and m.size==pin['bytes']
                with tar.extractfile(m) as src,tmp.open('xb') as out:shutil.copyfileobj(src,out,2**20)
                found=True
            assert found
        assert sha(tmp)==pin['sha256']
        tmp.chmod(0o400)
        tmp.rename(database)
    assert database.stat().st_size==pin['bytes'] and sha(database)==pin['sha256']
    cmd=['bwrap','--unshare-all','--die-with-parent']
    for p in sorted(FS.iterdir()):
        if p.name in {'dev','proc','tmp','run','Volumes','result','clearml_agent_cache','inputs','production-db.sqlite'}:continue
        cmd+=['--symlink',os.readlink(p),'/'+p.name] if p.is_symlink() else ['--ro-bind',str(p),'/'+p.name]
    (C/'work').mkdir(exist_ok=True)
    cmd+=['--ro-bind',str(I),'/inputs','--ro-bind',str(database),'/production-db.sqlite','--bind',str(C/'work'),'/clearml_agent_cache',
          '--bind',str(OUT),'/result','--dev','/dev','--proc','/proc','--tmpfs','/tmp','--tmpfs','/run','--remount-ro','/','--clearenv']
    for k,v in dict(PATH='/usr/bin:/bin',HOME='/tmp',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1').items():
        cmd+=['--setenv',k,v]
    cmd+=['--chdir','/result','/usr/bin/python3.12','-Bu','/inputs/charge68.py']
    subprocess.run(cmd,check=True)


if __name__=='__main__':
    with (BASE/'charge.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
