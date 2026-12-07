"""Stage the registered historical join and exact ClearML input bytes for 24/33."""
import ast
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
import shlex
import subprocess
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request

from collect_revised_coverage import CoverageReader, ROOT
from collect_verified_coverage import FILES, FILES_NETLOCS, MAX_RECEIPT_BYTES
from prepare_control_census import digest, metadata_for

SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
       '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3', 'lbin@10.100.11.216']
REMOTE = '/run/media/lbin/data/recover-before-fuse/V2V-units24-33-strict-join-20261126'
UNITS = (24, 33)


def put(name, body, *, remote_root=REMOTE):
    target = shlex.quote(f'{remote_root}/inputs/{name}')
    expected = shlex.quote(digest(body) + '  ' + f'{remote_root}/inputs/{name}')
    subprocess.run([*SSH, f'if test -f {target}; then cat >/dev/null; '
                          f'printf "%s\\n" {expected} | sha256sum -c - >/dev/null; '
                          f'else umask 077; set -C; cat > {target}; fi'], input=body, check=True)


def stage(n, *, remote_root=REMOTE, transfer=None):
    from prepare_historical_join import source_ready
    client = CoverageReader()
    reg = json.loads((ROOT / f'historical-unit{n}-join-task.json').read_bytes())
    task = client.get_task(reg['task'])
    src = task['script']['diff']
    assert task['parent'] == reg['parent'] and digest(src.encode()) == reg['source_sha256']
    tree = ast.parse(src)
    constants = {x.targets[0].id: ast.literal_eval(x.value) for x in tree.body
                 if isinstance(x, ast.Assign) and isinstance(x.targets[0], ast.Name)
                 and x.targets[0].id in ('ASSET', 'SPECS')}
    spec, = constants['SPECS']
    assert spec['unit'] == n
    route_node, = [x for x in ast.walk(tree) if isinstance(x, ast.Assign)
                   and isinstance(x.targets[0], ast.Name) and x.targets[0].id == 'routes']
    routes = ast.literal_eval(route_node.value)
    refs = [reg['readback'], constants['ASSET']]
    upstream = {}
    for kind, tid in routes.items():
        dep = client.get_task(tid)
        assert source_ready(dep,n)
        upstream[tid] = dep['script']['diff']
        key = f'unit{n}-independent-{kind}'
        a = metadata_for(dep, key)
        refs.append(dict(task=tid, key=key, bytes=a['content_size'], sha256=a['hash']))
    put(f'unit{n}-source.py', src.encode(), remote_root=remote_root)
    for tid, script in upstream.items():
        put(f'unit{n}-{tid}-source.py', script.encode(), remote_root=remote_root)
    refs.append(dict(task=spec['producer'], **spec['archive']))
    for ref in refs:
        dep = client.get_task(ref['task'])
        art = metadata_for(dep, ref['key'])
        assert (art['hash'], art['content_size']) == (ref['sha256'], ref['bytes'])
        name = f'unit{n}-{ref["key"]}.artifact'
        if ref['bytes'] <= MAX_RECEIPT_BYTES:
            body = client.read_artifact(art)
            assert len(body) == ref['bytes'] and digest(body) == ref['sha256']
            put(name, body, remote_root=remote_root)
        else:
            (transfer or stream_archive)(client, art, name, ref, remote_root=remote_root)
        print(n, ref['key'], ref['bytes'], flush=True)
    manifest = {'registration': reg, 'refs': refs, 'source_tasks': sorted(upstream)}
    put(f'unit{n}-inputs.json', json.dumps(manifest, sort_keys=True).encode(), remote_root=remote_root)


def stream_archive(client, art, name, ref, *, remote_root=REMOTE):
    u = urlsplit(art['uri'])
    assert u.scheme == 'http' and u.netloc in FILES_NETLOCS and not (u.fragment or u.query)
    req = Request(urlunsplit(('http', urlsplit(FILES).netloc, u.path, '', '')),
                  headers={'Authorization': client.authorization, 'Accept-Encoding': 'identity'})
    target = shlex.quote(f'{remote_root}/inputs/{name}')
    remote = subprocess.check_output(
        [*SSH, f'if test -f {target}; then stat -c %s {target}; sha256sum {target}; else echo absent; fi'],
        text=True).splitlines()
    size, pin = (0, None) if remote == ['absent'] else (int(remote[0]), remote[1].split()[0])
    assert 0 <= size <= ref['bytes']
    if size == ref['bytes']:
        assert pin == ref['sha256']
        return

    def relay(source, length, write):
        while length:
            block = source.read(min(1024**2, length))
            if not block:
                raise ValueError(f'{name} ended with {length} bytes missing')
            write(block)
            length -= len(block)

    with client.opener.open(req, timeout=120) as inp:
        if size:
            prefix = hashlib.sha256()
            relay(inp, size, prefix.update)
            assert prefix.hexdigest() == pin
            receive = (f'umask 077; test "$(stat -c %s {target})" = {size} '
                       f'&& cat >> {target}')
        elif pin:
            receive = f'umask 077; test -f {target} && test ! -s {target} && cat >> {target}'
        else:
            receive = f'umask 077; set -C; cat > {target}'
        with subprocess.Popen([*SSH, receive], stdin=subprocess.PIPE) as receiver:
            try:
                relay(inp, ref['bytes'] - size, receiver.stdin.write)
                assert not inp.read(1)
            finally:
                receiver.stdin.close()
            if receiver.wait():
                raise RuntimeError(f'216 did not accept {name}')
    expected = shlex.quote(ref['sha256'] + '  ' + f'{remote_root}/inputs/{name}')
    subprocess.run([*SSH, f'printf "%s\\n" {expected} | sha256sum -c -'], check=True)


if __name__ == '__main__':
    subprocess.run([*SSH, 'mountpoint -q /run/media/lbin/data && '
                    f'umask 077 && mkdir -p {REMOTE}/inputs'], check=True)
    with ThreadPoolExecutor(max_workers=2) as workers:
        list(workers.map(stage, UNITS))
