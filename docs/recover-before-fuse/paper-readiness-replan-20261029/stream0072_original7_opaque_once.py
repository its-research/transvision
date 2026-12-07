"""Mac transport only: no hashing, numerics, compilation or oracle loading.

Run only after the approved original0072 attempt exits successfully and fresh
112 resource admission passes. The remote verifier enforces the terminal gate.
"""
from pathlib import Path
import argparse,json,shutil,subprocess

BASE=Path('/Volumes/Data/test/recover-before-fuse')
SOURCE=BASE/'local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher1337-unused-own-decoded-resource-admission-20261030/sequence0072/source_preparation.json'
REMOTE='/home/lbin/rbf-approved0072-terminal-collection-preparation-20261104'

def identity(p):
    s=p.stat();return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--receipt-directory',type=Path,required=True)
    args=parser.parse_args();out=args.receipt_directory.absolute()
    assert out.is_relative_to(BASE) and not any(p.is_symlink() for p in (out,*out.parents))
    files=json.loads(SOURCE.read_text())['original_files'];before={}
    for row in files:
        p=Path(row['path']);assert p.is_relative_to(BASE) and not any(x.is_symlink() for x in (p,*p.parents))
        assert p.is_file() and p.stat().st_size==row['bytes'];before[str(p)]=identity(p)
    out.mkdir(exist_ok=False)
    with (out/'remote.stdout').open('xb') as stdout,(out/'remote.stderr').open('xb') as stderr:
        proc=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112',
                               'python3 '+REMOTE+'/verify0072_original7_stream_once.py --authorization '+REMOTE+'/actual-human-original7-stream-grant.json'],
                              stdin=subprocess.PIPE,stdout=stdout,stderr=stderr)
        try:
            for row in files:
                p=Path(row['path']);assert identity(p)==before[str(p)]
                with p.open('rb') as f:shutil.copyfileobj(f,proc.stdin,4*1024**2)
                assert identity(p)==before[str(p)],'source changed during transport'
            proc.stdin.close();code=proc.wait()
        except BaseException:
            proc.stdin.close();proc.wait();raise
    assert code==0,'remote source verification failed; preserve, no retry'
    for row in files:assert identity(Path(row['path']))==before[row['path']]
    (out/'transport-complete.json').write_text(json.dumps(dict(SSH_exit_code=code,Mac_computation=False,source_metadata_stable=True))+'\n')

if __name__=='__main__':main()
