"""Run the three isolated roundoff checks, sequentially, with verified readback."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

BASE=Path(__file__).resolve().parents[1]
FS=BASE.parent/'teacher2027-independent/runtime-admission/unpack-e5b249d9-first/bundle/rootfs'
INPUT=BASE/'inputs'
OUT=BASE/'result'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify(n):
    path=OUT/f'unit{n}'/'roundoff-review.json'
    report=json.loads(path.read_bytes());assert report['unit']==n and report['workers']==8
    assert report['program_sha']==sha(INPUT/'roundoff_216.py') and report['stage_sha']==sha(INPUT/'stage.json')
    assert set(report['rank_receipts'])=={str(i) for i in range(8)}
    ranks=[path.parent/f'rank-{i}-result.json' for i in range(8)]
    assert all(sha(p)==report['rank_receipts'][str(i)] for i,p in enumerate(ranks))
    assert len({json.loads(p.read_bytes())['pid'] for p in ranks})==8
    return dict(unit=n,sha256=sha(path),within_registered_tolerance=report['within_registered_tolerance'])


def main():
    OUT.mkdir(exist_ok=True)
    completed=[]
    for n in (53,75,78):
        if not (OUT/f'unit{n}'/'roundoff-review.json').exists():
            archive=INPUT/f'unit{n}.tar.gz'
            stage=json.loads((INPUT/'stage.json').read_bytes())
            unit,=[r for r in stage['units'] if r['unit']==n]
            while not archive.is_file() or archive.stat().st_size < unit['archive']['bytes']:
                time.sleep(5)
            cache=BASE/f'cache-{n}';cache.mkdir(mode=0o700)
            cmd=['bwrap','--unshare-all','--die-with-parent']
            for p in sorted(FS.iterdir()):
                if p.name in {'dev','proc','tmp','run','Volumes','result','inputs','clearml_agent_cache'}:continue
                cmd+=(['--symlink',os.readlink(p),'/'+p.name] if p.is_symlink() else ['--ro-bind',str(p),'/'+p.name])
            cmd+=['--ro-bind',str(INPUT),'/inputs','--bind',str(OUT),'/result','--bind',str(cache),'/clearml_agent_cache',
                  '--dev','/dev','--proc','/proc','--tmpfs','/tmp','--tmpfs','/run','--remount-ro','/','--clearenv']
            for k,v in dict(PATH='/usr/bin:/bin',HOME='/tmp',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                            MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1').items():
                cmd+=['--setenv',k,v]
            cmd+=['--chdir','/result','/usr/bin/python3.12','-Bu','/inputs/roundoff_216.py',str(n)]
            with (OUT/f'unit{n}-console.log').open('xb') as log:
                subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        completed.append(verify(n))
        print('Verified unit',n,completed[-1],flush=True)
    temp=OUT/'terminal.tmp'
    temp.write_text(json.dumps(dict(units=completed,stage_sha=sha(INPUT/'stage.json'),launcher_sha=sha(Path(__file__))),sort_keys=True))
    os.replace(temp,OUT/'terminal.json')

if __name__=='__main__':main()
