"""Prefetch remaining hash-locked wheels; preserve the original live pip process.

pip 25.3 checks an existing download-dir wheel against --require-hashes.
Publish verified bytes atomically without overwriting an existing destination.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from urllib.parse import unquote, urlsplit

import requests

ROOT = Path('/Volumes/Data/test/recover-before-fuse/branch-state-SSH112-runtime-20261021')
DEST = '/home/lbin/rbf-branch-state-runtime-20261021'
HOST = 'lbin@10.100.35.112'
LOCK_SHA = '55003f23aa79243bd0f33145180f0899c30c2767861f1701bf5ce03286823f51'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def download(row):
    name, url, pin, filename = row
    path = ROOT / 'prefetched-wheels' / filename
    if path.exists():
        assert path.is_file() and not path.is_symlink() and digest(path) == pin
    else:
        partial = path.with_name(path.name+'.partial')
        assert not partial.exists(), 'preserve prior incomplete download, no automatic retry'
        with requests.get(url, stream=True, timeout=(20, 120), allow_redirects=False,
                          headers={'Accept-Encoding': 'identity'}) as response:
            response.raise_for_status()
            assert response.status_code == 200 and response.headers.get('Content-Encoding', 'identity') == 'identity'
            expected = int(response.headers['Content-Length'])
            assert 0 < expected < 2*1024**3 and shutil.disk_usage(ROOT).free > expected+8*1024**3
            h = hashlib.sha256()
            size = 0
            with partial.open('xb') as output:
                for block in response.iter_content(1024**2):
                    size += len(block)
                    assert size <= expected
                    h.update(block)
                    output.write(block)
            assert size == expected and h.hexdigest() == pin
        partial.rename(path)
    return dict(name=name, path=str(path), filename=filename, bytes=path.stat().st_size, sha256=pin)


def publish(row):
    # scp creates only a dedicated prefetch file. The remote Python verifies
    # bytes before creating the final link; pip's active temp files are untouched.
    stage = DEST+'/prefetch-staging/'+row['filename']+'.incoming'
    subprocess.run(['scp', '-q', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                    row['path'], HOST+':'+stage], check=True, timeout=600)
    program = '''import hashlib,json,os,sys
from pathlib import Path
root=Path('/home/lbin/rbf-branch-state-runtime-20261021')
name,pin,size=sys.argv[1],sys.argv[2],int(sys.argv[3])
assert Path(name).name==name and name.endswith('.whl')
p=root/'prefetch-staging'/(name+'.incoming');target=root/'wheels'/name
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
assert p.is_file() and not p.is_symlink() and p.stat().st_size==size and sha(p)==pin
try:os.link(p,target)
except FileExistsError:
 assert target.is_file() and not target.is_symlink() and target.stat().st_size==size and sha(target)==pin
assert target.stat().st_size==size and sha(target)==pin
print(json.dumps(dict(path=str(target),bytes=size,sha256=pin,atomic_publish_verified=True,original_download_untouched=True)))
'''
    command = ['/usr/bin/python3', '-', row['filename'], row['sha256'], str(row['bytes'])]
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', HOST,
                             shlex.join(command)], input=program, text=True,
                            capture_output=True, check=True, timeout=180)
    return json.loads(result.stdout)


def main():
    assert digest(ROOT/'requirements.lock') == LOCK_SHA
    work = ROOT/'prefetched-wheels'
    work.mkdir(exist_ok=True)
    with (work/'prefetch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = work/'prefetch-readback.json'
        assert not record.exists(), 'existing attempt must be inspected before any retry'
        rows = []
        for line in (ROOT/'requirements.lock').read_text().splitlines():
            match = re.fullmatch(r'([A-Za-z0-9_.-]+) @ (https://\S+) --hash=sha256:([0-9a-f]{64})', line)
            assert match
            name, url, pin = match.groups()
            address = urlsplit(url)
            assert address.hostname in {'files.pythonhosted.org', 'download.pytorch.org', 'download-r2.pytorch.org'}
            filename = unquote(address.path.rsplit('/', 1)[-1])
            assert re.fullmatch(r'[A-Za-z0-9_.+\-]+\.whl', filename)
            if name not in {'torch', 'numpy', 'scipy'}:
                rows.append((name, url, pin, filename))
        assert len(rows) == 23 and len({r[3] for r in rows}) == 23
        # No active pip temp or destination file is removed or overwritten.
        setup = "from pathlib import Path; import shutil; p=Path('/home/lbin/rbf-branch-state-runtime-20261021'); assert shutil.disk_usage(p).free>16*1024**3; (p/'prefetch-staging').mkdir(exist_ok=True); assert (p/'wheels').is_dir()"
        subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', HOST,
                        shlex.join(['/usr/bin/python3', '-c', setup])], check=True, timeout=30)
        state = dict(started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                     lock_sha256=LOCK_SHA, requested=len(rows), completed=[], failures=[],
                     original_download_stopped=False, environment_installed=False)
        record.write_text(json.dumps(state, indent=2)+'\n')
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(download, row): row[0] for row in rows}
            for future in as_completed(futures):
                try:
                    row = future.result()
                    row['remote_readback'] = publish(row)
                    state['completed'].append(row)
                    print(json.dumps(dict(stage='locked_wheel_published', name=row['name'], bytes=row['bytes'])), flush=True)
                except Exception as error:
                    state['failures'].append(dict(name=futures[future], type=type(error).__name__, error=str(error), automatic_retry=False))
                state['checked_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                record.write_text(json.dumps(state, indent=2)+'\n')
        state['finished'] = True
        record.write_text(json.dumps(state, indent=2)+'\n')
        print(json.dumps(state), flush=True)
        assert not state['failures'], 'preserved prefetch failure; do not retry automatically'


if __name__ == '__main__':
    main()
