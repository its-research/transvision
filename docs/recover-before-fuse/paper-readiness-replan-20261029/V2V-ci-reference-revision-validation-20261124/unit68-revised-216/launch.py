"""Launch the unit 68 scientific computation on its read-only, pinned 216 inputs."""
from pathlib import Path
import hashlib
import json
import os
import socket
import subprocess
import zipfile

BASE=Path(__file__).resolve().parents[1]
CH=BASE.parent/'V2V-unit68-charge-20261127'
ROOTFS=BASE.parent/'teacher2027-independent/runtime-admission/unpack-e5b249d9-first/bundle/rootfs'
RUNTIME=BASE/'work/runtime'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    assert socket.gethostname()=='lbin-LEGION-REN7000K-26IOB' and os.path.ismount('/run/media/lbin/data')
    chstage=json.loads((CH/'inputs/stage.json').read_bytes())
    assert all(sha(CH/'inputs'/k)==v for k,v in chstage['files'].items())
    stage=json.loads((BASE/'inputs/stage.json').read_bytes())
    assert all(sha(BASE/'inputs'/k)==v for k,v in stage['files'].items())
    assert sha(CH/'inputs/stage.json')==stage['charge_stage_sha256']
    zipfile_path=BASE.parent/'V2V-roundoff-53-75-78-216/inputs/runtime.zip'
    assert sha(zipfile_path)=='8abf20e0d3d7e0edd48b76c6a71036cd25b3fc3230fce617f10a905449e1a1c9'
    RUNTIME.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(zipfile_path) as z:
        for name in z.namelist():
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            p=RUNTIME/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(name))
    cmd=['bwrap','--unshare-all','--die-with-parent']
    mounts={'/charge':CH,'/production-db.sqlite':CH/'cache/original.sqlite','/inputs':BASE/'inputs','/clearml_agent_cache':BASE/'work'}
    for p in sorted(ROOTFS.iterdir()):
        if p.name in {'dev','proc','tmp','run','Volumes','result'} or '/'+p.name in mounts:continue
        cmd+=['--symlink',os.readlink(p),'/'+p.name] if p.is_symlink() else ['--ro-bind',str(p),'/'+p.name]
    (BASE/'work/component-relations.sqlite').touch(exist_ok=True)
    for dest,source in mounts.items():cmd+=['--ro-bind',str(source),dest]
    cmd+=['--ro-bind',str(CH/'cache/work/component-relations.sqlite'),'/clearml_agent_cache/component-relations.sqlite',
          '--bind',str(BASE/'result'),'/result','--dev','/dev','--proc','/proc','--tmpfs','/tmp','--tmpfs','/run','--remount-ro','/','--clearenv']
    for k,v in dict(PATH='/usr/bin:/bin',HOME='/tmp',PYTHONPATH='/charge/inputs',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1').items():cmd+=['--setenv',k,v]
    cmd+=['--chdir','/result','/usr/bin/python3.12','-Bu','/inputs/review.py']
    subprocess.run(cmd,check=True)


if __name__=='__main__':main()
