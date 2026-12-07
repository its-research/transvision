"""Preserve only user-authorized teacher2642 before replacement, using no GPU.

Freeze its computation tree while archiving raw outputs and SQLite journals;
resume in finally. Formal ClearML stop is a later action after archive readback.
Never open or recover the source databases. Other task processes are untouched.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['NVIDIA_VISIBLE_DEVICES'] = 'void'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import hashlib
import json
import shutil
import signal
import tarfile
import time
from pathlib import Path
import requests
from clearml import Task
from clearml.backend_api.session import Session

TARGET = '2642a57055da45d19d817b131d84fac1'
ENTRY = 'teacher3407_compact_four_A100.py'
ENTRY_SHA = 'da299e0c8ed690fc36e5edfa93675e89d3811f457ee66bb4478d1fa100aba68b'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def proc_info(pid):
    p = Path('/proc') / str(pid)
    fields = (p / 'stat').read_text().rsplit(')', 1)[1].split()
    return dict(pid=pid, state=fields[0], ppid=int(fields[1]), start=fields[19])


def confirmed_process_tree(matches, inventory, identities, helper_pid):
    """Accept duplicate launch/compute matches only in one proved ancestry tree."""
    assert matches and len(set(matches)) == len(matches)
    assert len({identities[pid] for pid in matches}) == 1, 'different cwd/container identities'
    trees = {}
    for root in matches:
        selected = {root}
        while True:
            expanded = selected | {pid for pid, info in inventory.items() if info['ppid'] in selected}
            if expanded == selected:
                break
            selected = expanded
        trees[root] = selected
    roots = [root for root, tree in trees.items() if set(matches) <= tree]
    assert len(roots) == 1, 'unrelated or ambiguous teacher processes'
    root = roots[0]
    selected = trees[root]
    assert helper_pid not in selected and len(selected) >= 5
    return root, selected


def main():
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
                     task_name='authorized teacher3407 replacement preserve raw outputs',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False)
    task.output_uri = 'http://10.100.34.118:8081'
    assert task.id != TARGET and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert str(Task.get_task(task_id=TARGET).status) == 'in_progress'
    matches = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            argv = (p / 'cmdline').read_bytes().split(b'\0')
            if not any(Path(os.fsdecode(arg)).name == ENTRY for arg in argv if arg):
                continue
            env = (p / 'environ').read_bytes().split(b'\0')
            if ('CLEARML_TASK_ID=' + TARGET).encode() not in env:
                continue
            source = p / 'cwd' / ENTRY
            if not source.is_file() or sha(source) != ENTRY_SHA:
                continue
            matches.append(p)
        except (OSError, PermissionError):
            continue
    assert matches, 'no teacher process matched task ID and source SHA'
    inventory = {}
    for p in Path('/proc').iterdir():
        if p.name.isdigit():
            try:
                inventory[int(p.name)] = proc_info(int(p.name))
            except OSError:
                pass
    identities = {}
    for p in matches:
        cwd = (p / 'cwd').stat()
        identities[int(p.name)] = (cwd.st_dev, cwd.st_ino, os.readlink(p / 'ns/pid'))
    root_pid, selected = confirmed_process_tree([int(p.name) for p in matches], inventory, identities, os.getpid())
    proc = Path('/proc') / str(root_pid)
    base = proc / 'cwd/rbf-final-refit-capacity-witness-teacher'
    assert base.is_dir()
    assert all((base / f'rank-{r}').is_dir() for r in range(4))
    assert (base / 'exclusive-source-manifest.json').is_file()
    # Only freeze this confirmed teacher's existing descendant tree.
    frozen = []
    out = Path('/tmp') / ('teacher-preservation-' + task.id)
    out.mkdir(exist_ok=False)
    archives = []
    try:
        for pid in sorted(selected):
            current = proc_info(pid)
            assert current['start'] == inventory[pid]['start'] and current['state'] != 'T'
            os.kill(pid, signal.SIGSTOP)
            frozen.append(pid)
        deadline = time.monotonic() + 30
        while not all(proc_info(pid)['state'] in ('T', 't', 'Z') for pid in frozen):
            assert time.monotonic() < deadline, 'freeze confirmation timeout'
            time.sleep(.1)
        metadata = sorted(p for p in base.iterdir() if p.is_file() and p.suffix in ('.json', '.jsonl', '.tmp'))
        groups = [('metadata', metadata)] + [
            (f'rank-{rank}', sorted(p for p in (base / f'rank-{rank}').rglob('*') if p.is_file()))
            for rank in range(4)]
        raw_bytes = sum(p.stat().st_size for _, files in groups for p in files)
        assert raw_bytes * 1.02 + 1024**3 < shutil.disk_usage(out).free
        for key, files in groups:
            assert files, key
            records = []
            archive = out / (key + '.tar.gz')
            with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
                for p in files:
                    assert not p.is_symlink()
                    assert not any(q.is_symlink() for q in p.parents if q != base and base in q.parents)
                    name = str(p.relative_to(base))
                    record = dict(name=name, bytes=p.stat().st_size, sha256=sha(p))
                    tar.add(p, arcname=name, recursive=False)
                    assert p.stat().st_size == record['bytes'] and sha(p) == record['sha256']
                    records.append(record)
            with tarfile.open(archive, 'r:gz') as tar:
                members = tar.getmembers()
                assert len(members) == len(records)
                for member, expected in zip(members, records):
                    assert member.isfile() and member.name == expected['name'] and member.size == expected['bytes']
                    h = hashlib.sha256()
                    with tar.extractfile(member) as f:
                        for block in iter(lambda: f.read(1024**2), b''):
                            h.update(block)
                    assert h.hexdigest() == expected['sha256']
            task.upload_artifact(key, artifact_object=archive, wait_on_upload=True)
            task.reload()
            a = task.artifacts[key]
            assert a.hash == sha(archive) and a.size == archive.stat().st_size
            total, h = 0, hashlib.sha256()
            with requests.get(a.url, headers=Session().add_auth_headers({'Accept-Encoding': 'identity'}),
                              stream=True, allow_redirects=False, timeout=(15,120)) as response:
                response.raise_for_status()
                response.raw.decode_content = False
                for block in iter(lambda: response.raw.read(1024**2), b''):
                    total += len(block)
                    assert total <= a.size
                    h.update(block)
            assert total == a.size and h.hexdigest() == a.hash
            record = dict(key=key, bytes=a.size, sha256=a.hash, files=records, full_remote_readback=True)
            archives.append(record)
            print(json.dumps(dict(stage='teacher_raw_preserved', key=key, files=len(records), bytes=a.size)), flush=True)
        receipt = dict(target_task=TARGET, target_pid=int(proc.name), target_processes={pid: inventory[pid] for pid in selected},
                       frozen_pids=frozen, archives=archives, original_source_sha256=ENTRY_SHA,
                       snapshot_kind='frozen-process raw files including journals; no SQLite recovery',
                       source_files_untouched=True, GPU_used=False, scientific_acceptance=False)
        path = out / 'preservation.json'
        path.write_text(json.dumps(receipt, indent=2) + '\n')
        task.upload_artifact('preservation', artifact_object=path, wait_on_upload=True)
    finally:
        for pid in reversed(frozen):
            try:
                if proc_info(pid)['start'] == inventory[pid]['start']:
                    os.kill(pid, signal.SIGCONT)
            except (ProcessLookupError, FileNotFoundError):
                pass
    task.close()


if __name__ == '__main__':
    main()
