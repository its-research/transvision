"""Unpublished four-card ClearML software-runtime candidate; no model execution.

Specific publication/execution approval and a fresh non-overlap dispatcher are
required. Never enqueue this file directly from a historical resource snapshot.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import shutil
import subprocess
import tarfile
import time
import traceback

FILES = 'http://10.100.34.118:8081'
BASE = FILES+'/Thesis/Recover-Before-Fuse/Diagnostics/SparseCoop%20ubuntu26-2%20six%20frozen%20files%20authorized%20publication%2020261024.a653a05bf5904d9285e7b8dc7fb48cb0/artifacts/'
ASSETS = [
    ('frozen-runtime.tar.gz', 2392552132, 'e27c561ee6ff083a6834ee8ded2632f74cbf7bb12ed92040adac35fddf22b2a7', BASE+'frozen-runtime.tar.gz/frozen-runtime.tar.gz'),
    ('python-base-libraries.tar.gz', 53072125, '0b55237da5fb0a30ea987717c82fc81f85df223a80bd2380de0e46613b73654b', BASE+'python-base-libraries.tar.gz/python-base-libraries.tar.gz'),
    ('public-native-build-prerequisites.tar.gz', 1357245, 'f575ef3795b06cc670009879348a3563ee8bdc789e97ae12ffdb8d7c6d5ea727',
     FILES+'/Thesis/Recover-Before-Fuse/Diagnostics/SparseCoop%20original%20public%20software%20prerequisite%20mirror%2020261024.535500e0eece4125919040355b3ebd43/artifacts/public-native-build-prerequisites.tar.gz/public-native-build-prerequisites.tar.gz'),
]
COMPONENT_BYTES = 10824
COMPONENT_SHA = '28ad027a66227e255def53e97378cd4cba98ec7202c2a0f62d219e985d1b1e29'
WORKERS = {'ubuntu26-2:gpu0,1,2,3', 'ubuntu26-2:gpu4,5,6,7'}
RESERVE = 8*1024**3


def need(ok, message):
    if not ok:
        raise ValueError(message)


def select_worker_binding(worker, serialized):
    need(worker in WORKERS, 'actual worker is one original four-card group')
    bindings = json.loads(serialized)
    need(type(bindings) is dict and set(bindings) == WORKERS,
         'both shared-queue consumers have explicit frozen bindings')
    all_uuids = set()
    for name, binding in bindings.items():
        need(type(binding) is dict and set(binding) == {'GPU_UUIDs', 'cache_parent'},
             'only original UUID and storage bindings')
        uuids = binding['GPU_UUIDs']
        need(type(uuids) is list and len(uuids) == 4 and
             all(type(value) is str and value.startswith('GPU-') for value in uuids),
             'four explicit GPU UUID strings')
        need(len(set(uuids)) == 4 and not all_uuids.intersection(uuids),
             'shared-queue groups are physically disjoint')
        need(type(binding['cache_parent']) is str and Path(binding['cache_parent']).is_absolute(),
             'explicit absolute cache parent for each group')
        all_uuids.update(uuids)
    return bindings[worker]


def fingerprint(path):
    digest = hashlib.sha256()
    count = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''):
            digest.update(block)
            count += len(block)
    return dict(bytes=count, sha256=digest.hexdigest())


def download(url, path, size, expected):
    import requests
    from clearml.backend_api.session import Session
    need(url.startswith(FILES+'/'), 'original file-server destination only')
    with requests.get(url, headers=Session().add_auth_headers({'Accept-Encoding': 'identity'}),
                      stream=True, allow_redirects=False, timeout=(15, 120)) as response:
        response.raise_for_status()
        need(response.status_code == 200, 'exact download status')
        response.raw.decode_content = False
        count = 0
        with path.open('xb') as target:
            for block in iter(lambda: response.raw.read(4*1024**2), b''):
                count += len(block)
                need(count <= size, 'download size exceeds registered source')
                target.write(block)
            target.flush()
            os.fsync(target.fileno())
    need(fingerprint(path) == dict(bytes=size, sha256=expected), 'full saved download identity')


"""Restore frozen archives; allow exact duplicates only within this restoration.

Unknown pre-existing files always fail. Original tar order and metadata handling
are retained, including later-member timestamps. No model code is imported.
"""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import stat
import subprocess
import tarfile


def restore_need(ok,message):
    if not ok:raise ValueError(message)


def restore_signature(archive,member):
    row=dict(mode=member.mode,uid=member.uid,gid=member.gid)
    if member.isfile():
        digest=hashlib.sha256();n=0
        with archive.extractfile(member) as f:
            for b in iter(lambda:f.read(1024**2),b''):n+=len(b);digest.update(b)
        restore_need(n==member.size,'exact runtime member bytes')
        row.update(kind='file',bytes=n,sha256=digest.hexdigest())
    else:row.update(kind='symlink' if member.issym() else 'hardlink',linkname=member.linkname)
    return row


def restore_target(root,name):
    p=PurePosixPath(name)
    restore_need(name and not p.is_absolute() and '..' not in p.parts and str(p)==name,'safe runtime member path')
    restore_need(name in ('opt/cooptrack','work') or name.startswith(('opt/cooptrack/','work/')),'original runtime prefixes')
    target=root/name
    restore_need(not any(p.is_symlink() for p in target.parents),'no existing symlink parent')
    return target


def safe_runtime_members(path,all_members,duplicates,target_root=Path('/')):
    seen=set();payload=0;members={}
    with tarfile.open(path,'r|gz') as archive:
        for m in archive:
            name=m.name.rstrip('/');restore_need(name not in seen,'unique member within each archive');seen.add(name)
            target=restore_target(target_root,name)
            restore_need(m.isfile() or m.isdir() or m.issym() or m.islnk(),'ordinary runtime member type')
            if m.isdir():
                restore_need(not target.is_symlink() and (not target.exists() or target.is_dir()),'ordinary runtime directory')
                continue
            # This pre-scan happens before any archive extraction. It never
            # admits a file that already exists in the original container.
            restore_need(not target.exists() and not target.is_symlink(),'unknown existing runtime file')
            if m.issym() or m.islnk():
                link=m.linkname
                if not link.startswith('/'):
                    link=posixpath.join(posixpath.dirname(name),link) if m.issym() else link
                link=posixpath.normpath('/'+link.lstrip('/'))
                restore_need(link.startswith(('/opt/cooptrack/','/work/')),'runtime link stays within original roots')
            row=restore_signature(archive,m);members[name]=row
            if m.isfile():payload+=m.size
            if name in all_members:
                old=all_members[name]
                restore_need(old['signature']==row,'different-content/type/permission/ownership overlap rejected')
                duplicates.append(dict(path=name,first_archive=old['archive'],later_archive=path.name,
                    content_identical=True,complete_member_metadata_identical=True,
                    first=old['signature'],later=row))
            else:all_members[name]=dict(archive=path.name,signature=row)
    return dict(member_count=len(seen),regular_payload_bytes=payload),members


def runtime_duplicate_digest(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def verify_restored_member(root,name,expected):
    path=restore_target(root,name);s=path.lstat()
    restore_need((s.st_mode&0o7777,s.st_uid,s.st_gid)==(expected['mode'],expected['uid'],expected['gid']),'restored mode/ownership')
    kind=expected['kind']
    if kind=='symlink':
        restore_need(stat.S_ISLNK(s.st_mode) and os.readlink(path)==expected['linkname'],'exact restored symlink')
    elif kind=='hardlink':
        restore_need(stat.S_ISREG(s.st_mode),'restored hardlink is ordinary')
        target=root/expected['linkname'].lstrip('/')
        restore_need(target.stat().st_dev==s.st_dev and target.stat().st_ino==s.st_ino,'exact restored hardlink target')
    else:
        restore_need(stat.S_ISREG(s.st_mode) and s.st_size==expected['bytes'],'restored regular file')
        h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(1024**2),b''):h.update(b)
        restore_need(h.hexdigest()==expected['sha256'],'full restored file SHA')


def restore_verified_archive(path,members,owned,target_root=Path('/')):
    for name,row in members.items():
        target=restore_target(target_root,name)
        if name in owned:
            restore_need(owned[name]['signature']==row,'only this attempt exact owned duplicates')
            s=target.lstat()
            restore_need((s.st_dev,s.st_ino)==owned[name]['identity'],'same file created by this attempt')
            verify_restored_member(target_root,name,row)
        else:restore_need(not target.exists() and not target.is_symlink(),'unknown existing destination rejected')
    # The original extraction order and tar metadata semantics are unchanged.
    # Any overwritable file was just proved to be created by this attempt with
    # exactly the declared bytes, type, mode and ownership.
    subprocess.run(['tar','-xzf',str(path),'-C',str(target_root)],check=True)
    for name,row in members.items():
        verify_restored_member(target_root,name,row)
        s=(target_root/name).lstat()
        owned[name]=dict(signature=row,identity=(s.st_dev,s.st_ino))


def unpack_components(path, destination):
    destination.mkdir()
    saved = {}
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            need(member.isfile() and '/' not in member.name and '\\' not in member.name and
                 member.name not in ('', '.', '..') and member.name not in saved,
                 'unique flat regular component member')
            need(member.size <= 1024**2, 'bounded component source')
            data = archive.extractfile(member).read()
            need(len(data) == member.size, 'complete component member')
            with (destination/member.name).open('xb') as target:
                target.write(data)
            saved[member.name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    need(len(saved) == 9 and 'component-manifest.json' in saved, 'exact component package members')
    manifest = json.loads((destination/'component-manifest.json').read_bytes())
    need(set(manifest['members']) == set(saved)-{'component-manifest.json'}, 'exact component manifest')
    for name, spec in manifest['members'].items():
        need(saved[name] == spec, 'full component member identity')
    return saved


def main():
    from clearml import Task
    task = Task.init()
    params = task.get_parameters()
    # Initial errors stay in ClearML console; no workload begins before these.
    need(params.get('General/four_card_component_once_authorized') == 'yes', 'specific once authorization')
    worker = os.environ.get('CLEARML_WORKER_ID')
    selected = select_worker_binding(worker, params['General/candidate_bindings_json'])
    parent = Path(selected['cache_parent'])
    need(parent.is_absolute() and parent.is_dir() and not parent.is_symlink(), 'admitted existing cache parent')
    mount = json.loads(subprocess.check_output(['findmnt', '-J', '-T', str(parent), '-o', 'TARGET,SOURCE,FSTYPE'], text=True))
    rows = mount['filesystems']
    need(len(rows) == 1 and rows[0]['fstype'] in ('ext4', 'xfs'), 'native cache filesystem')
    out = parent/('rbf-fourcard-components-'+task.id)
    out.mkdir()  # Exclude resumed or reused attempts.
    started = time.monotonic()
    report = dict(task_id=task.id, worker=worker, started_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  passed=False, model_executed=False, dataset_executed=False,
                  actual_four_GPU_model_qualified=False, full_training_admitted=False,
                  teacher_modified=False, automatic_retry=False, stages=[])
    try:
        expected_uuids = selected['GPU_UUIDs']
        need(type(expected_uuids) is list and len(expected_uuids) == len(set(expected_uuids)) == 4,
             'four independently admitted UUIDs')
        gpu_rows = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).splitlines()
        need(set(row.strip() for row in gpu_rows) == set(expected_uuids), 'visible physical four UUID binding')
        busy = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], text=True).splitlines()
        need(not set(row.strip() for row in busy).intersection(expected_uuids), 'target GPUs not occupied')
        need(not Path('/opt/cooptrack').exists() and not Path('/work/native-py38-venv').exists(),
             'do not overwrite original environment')
        need(shutil.disk_usage(out).free >= sum(row[1] for row in ASSETS)+COMPONENT_BYTES+RESERVE,
             'compressed inputs plus retained output reserve')
        report['resources'] = dict(mount=rows[0], GPU_UUIDs=expected_uuids,
                                   initial_cache_free=shutil.disk_usage(out).free,
                                   initial_system_free=shutil.disk_usage('/').free)
        publisher = Task.get_task(task_id=params['General/components_publication_task'])
        asset = publisher.artifacts['four-card-runtime-components.tar.gz']
        need(asset.size == COMPONENT_BYTES and asset.hash == COMPONENT_SHA, 'registered frozen component package')
        package = out/'four-card-runtime-components.tar.gz'
        download(asset.url, package, COMPONENT_BYTES, COMPONENT_SHA)
        sources = out/'components'
        report['component_sources'] = unpack_components(package, sources)
        report['assets'] = []
        all_file_destinations = {}; duplicate_rows = []; archive_members = {}
        for name, size, sha, url in ASSETS:
            path = out/name
            download(url, path, size, sha)
            scan, members = safe_runtime_members(path, all_file_destinations, duplicate_rows)
            archive_members[name] = members
            report['assets'].append(dict(name=name, bytes=size, sha256=sha, **scan))
            report['stages'].append('saved_SHA_and_members:'+name)
        need(len(duplicate_rows) == 985 and runtime_duplicate_digest(duplicate_rows) == 'b753e0c88eec912945c70967a1fd2435b7e9be56840f2b7ddca4f8d6fe3fa249', "exact original duplicate witness")
        report["duplicate_count"] = len(duplicate_rows)
        report["duplicate_digest"] = runtime_duplicate_digest(duplicate_rows)
        payload = sum(row['regular_payload_bytes'] for row in report['assets'])
        need(shutil.disk_usage('/').free >= payload+RESERVE, 'system extraction payload plus retained reserve')
        # Exact pinned original archives only, after full SHA and path checks.
        owned = {}
        for name, size, sha, _ in ASSETS:
            need(fingerprint(out/name) == dict(bytes=size, sha256=sha), "archive unchanged before restoration")
            restore_verified_archive(out/name, archive_members[name], owned)
        python_link = Path('/opt/cooptrack/bin/python')
        need(not python_link.exists(), 'original python alias absent')
        python_link.symlink_to('python3.8')
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(sources),
                   LD_LIBRARY_PATH='/work/native-py38-venv/lib/python3.8/site-packages/torch/lib:/opt/cooptrack/lib:/opt/cooptrack/lib/public-system:/work/toolkit/usr/local/cuda-11.6/lib64')
        env.pop("LD_PRELOAD", None)
        report["child_library_path"] = env["LD_LIBRARY_PATH"]
        loader = subprocess.run(["/work/native-py38-venv/bin/python", "-B", "-c", 'import torch,sys,json,os; from pathlib import Path; root=Path("/work/native-py38-venv/lib/python3.8/site-packages/torch").resolve(); libs=sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines() if "libtorch_python.so" in line}); assert sys.version_info[:2]==(3,8); assert str(torch.__version__)=="1.13.0+cu116" and torch.version.cuda=="11.6"; assert os.path.commonpath([str(Path(torch.__file__).resolve()),str(root)])==str(root); assert libs and all(os.path.commonpath([str(Path(x).resolve()),str(root/"lib")])==str(root/"lib") for x in libs); print(json.dumps(dict(python=sys.version.split()[0],torch=str(torch.__version__),torch_cuda=torch.version.cuda,torch_file=torch.__file__,libtorch_python_paths=libs,model_executed=False)))'], env=env, capture_output=True, text=True, check=False)
        report["library_probe_exit_code"] = loader.returncode
        report["library_probe_stderr"] = loader.stderr
        need(loader.returncode == 0, "original Torch library resolution before component matrix")
        report["original_library_resolution"] = json.loads(loader.stdout)
        with (out/'components.stdout').open('xb') as stdout, (out/'components.stderr').open('xb') as stderr:
            child = subprocess.run(['/work/native-py38-venv/bin/python', '-B',
                                    str(sources/'run_original_runtime_components.py'),
                                    '--sources', str(sources), '--output', str(out/'component-results')],
                                   env=env, stdout=stdout, stderr=stderr, check=False)
        report['component_exit_code'] = child.returncode
        need(child.returncode == 0, 'original-runtime components failed; no retry')
        result = json.loads((out/'component-results/runtime-components-result.json').read_bytes())
        need(result['passed'] is True and result['actual_SparseCoop_model_step_qualified'] is False,
             'software-only completion and claim boundary')
        report['passed'] = True
    except BaseException as exc:
        report.update(error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
    finally:
        report.update(finished_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      wall_seconds=time.monotonic()-started, owned_directory_retained=str(out))
        small = [path for path in out.rglob('*') if path.is_file() and not path.is_symlink()
                 and path.suffix in ('.json', '.stdout', '.stderr') and 'components' not in path.relative_to(out).parts]
        report['registered_small_files'] = {str(path.relative_to(out)): fingerprint(path) for path in small}
        result_path = out/'software-runtime-result.json'
        with result_path.open('x') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
        for path in small+[result_path]:
            task.upload_artifact('runtime/'+str(path.relative_to(out)), artifact_object=str(path),
                                 wait_on_upload=True, delete_after_upload=False, retries=0)
        print(json.dumps(report), flush=True)
    need(report['passed'], 'runtime candidate failed; preserve same attempt')


if __name__ == '__main__':
    main()
