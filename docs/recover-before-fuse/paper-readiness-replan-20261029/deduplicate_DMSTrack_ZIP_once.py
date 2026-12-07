"""Linux-only exact duplicate source preservation; no implicit execution grant."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import stat

ROOT = Path('/home/lbin/Desktop/rbf-native-public-methods')
KEEP = ROOT/'DMSTrack-d3b9949-20261007/native-inference-inputs-v1/no_fusion_keep_all.zip'
REPLACE = ROOT/'DMSTrack-native-cost-20261008T044758160000Z-restoration-assets/no_fusion_keep_all.zip'
EXPECTED = 'c71996a1f9c36dd3a78eed38664b6530ded82255cd4754a93379ea27eedb8196'
SIZE = 6324129277
SCOPE = 'exact two DMSTrack ZIP paths hardlink deduplication once; preserve all bytes and paths'


def need(value, message):
    if not value:
        raise ValueError(message)


def identity(path):
    for item in (path, *path.parents):
        need(not item.is_symlink(), 'symlink path refused')
    s = path.stat()
    need(stat.S_ISREG(s.st_mode), 'ordinary file required')
    return dict(device=s.st_dev, inode=s.st_ino, bytes=s.st_size,
                mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns, links=s.st_nlink)


def fingerprint(path):
    before = identity(path)
    h = hashlib.sha256()
    n = 0
    with path.open('rb') as stream:
        need(os.fstat(stream.fileno()).st_ino == before['inode'], 'opened identity changed')
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(block)
            n += len(block)
    need(identity(path) == before and n == before['bytes'], 'source changed during read')
    return dict(**before, sha256=h.hexdigest())


def verify_pair(keep, replace, size, expected):
    a, b = fingerprint(keep), fingerprint(replace)
    need(a['bytes'] == b['bytes'] == size, 'exact byte count required')
    need(a['sha256'] == b['sha256'] == expected, 'full original SHA required')
    need(a['device'] == b['device'] and a['inode'] != b['inode'], 'same device distinct originals')
    need(a['links'] == b['links'] == 1, 'unexpected preexisting links')
    return a, b


def reject_open_files(identities):
    keys = {(v['device'], v['inode']) for v in identities}
    unknown = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            descriptors = list((proc/'fd').iterdir())
        except FileNotFoundError:
            continue
        except PermissionError:
            unknown.append(proc.name)
            continue
        for fd in descriptors:
            try:
                s = fd.stat()
            except FileNotFoundError:
                continue
            except PermissionError:
                unknown.append(proc.name)
                continue
            need((s.st_dev, s.st_ino) not in keys, 'source open by a process')
    need(not unknown, 'incomplete process visibility; no deduplication performed')


def replace_with_link(keep, replace, a, b):
    need(identity(keep) == {k:v for k,v in a.items() if k != 'sha256'}, 'keep identity changed')
    need(identity(replace) == {k:v for k,v in b.items() if k != 'sha256'}, 'replace identity changed')
    temp = replace.with_name(replace.name+'.dedup-approved-once-link')
    need(not temp.exists() and not temp.is_symlink(), 'prior temporary link must be preserved')
    os.link(keep, temp, follow_symlinks=False)
    s = temp.stat()
    need((s.st_dev, s.st_ino) == (a['device'], a['inode']), 'new link identity mismatch')
    # The source link changes ctime/nlink; content, inode, length and mtime must remain fixed.
    now = identity(keep)
    need(all(now[k] == a[k] for k in ('device','inode','bytes','mtime_ns')), 'source modified')
    need(identity(replace) == {k:v for k,v in b.items() if k != 'sha256'}, 'replacement changed')
    os.replace(temp, replace)
    fd = os.open(replace.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def main():
    need(platform.system() == 'Linux', 'no Mac computation')
    parser = argparse.ArgumentParser()
    parser.add_argument('--approval', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    g = json.loads(args.approval.read_bytes())
    need(g.get('approved') is True and g.get('scope') == SCOPE, 'specific actual grant required')
    need(g.get('keep_path') == str(KEEP) and g.get('replace_path') == str(REPLACE), 'exact paths')
    need(g.get('sha256') == EXPECTED and g.get('bytes') == SIZE, 'exact original source identity')
    need(type(g.get('human_approval_text')) is str and g['human_approval_text'].strip(), 'actual human reply')
    args.output.mkdir()
    r = dict(started=datetime.datetime.now().astimezone().isoformat(), scope=SCOPE,
             paths_preserved=True, source_bytes_preserved=True, completed=False,
             automatic_retry=False, model_or_event_executed=False)
    try:
        r['free_before'] = os.statvfs(KEEP.parent).f_bavail * os.statvfs(KEEP.parent).f_frsize
        a,b = verify_pair(KEEP,REPLACE,SIZE,EXPECTED)
        r['sources_before'] = [a,b]
        reject_open_files([a,b])
        (args.output/'before.json').write_text(json.dumps(r,indent=2)+'\n')
        replace_with_link(KEEP,REPLACE,a,b)
        x,y = fingerprint(KEEP),fingerprint(REPLACE)
        need(x == y and x['sha256'] == EXPECTED and x['links'] == 2, 'final full source proof')
        r.update(completed=True,sources_after=[x,y])
    except BaseException as e:
        r.update(error_type=type(e).__name__,error=str(e))
        raise
    finally:
        r['finished'] = datetime.datetime.now().astimezone().isoformat()
        r['free_after'] = os.statvfs(KEEP.parent).f_bavail * os.statvfs(KEEP.parent).f_frsize
        (args.output/'result.json').write_text(json.dumps(r,indent=2)+'\n')


if __name__ == '__main__':
    main()
