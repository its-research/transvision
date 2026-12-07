"""Publish and independently reopen admitted native bootstrap draw blocks."""
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory

from collect_native_clearml import metadata_for
from collect_native_m1 import download_verified
from read_native_metric_receipt import digest


MEMBERS = ('block.npz', 'receipt.json', 'staging-receipt.json')
QUALIFICATION_KEY = 'native-bootstrap-qualification'


def publish_qualification(task, proof):
    with TemporaryDirectory(prefix='native-qualification-upload-') as work:
        path = Path(work)/'qualification.json'
        raw = (json.dumps(proof,sort_keys=True)+'\n').encode()
        path.write_bytes(raw)
        if not task.upload_artifact(QUALIFICATION_KEY,path,wait_on_upload=True):
            raise RuntimeError('failed to register the native qualification binding')
    return hashlib.sha256(raw).hexdigest()


def read_qualification(client, task, runtime_sha256):
    from stage_native_bootstrap_resampled_qualification import require_live_qualification

    meta = metadata_for(task,QUALIFICATION_KEY)
    raw = client.read_artifact(meta)
    pin = hashlib.sha256(raw).hexdigest()
    if pin != meta['hash'] or len(raw) != meta['content_size']:
        raise ValueError('registered native qualification binding differs')
    if json.loads(raw) != require_live_qualification(client,runtime_sha256):
        raise ValueError('registered native qualification is not bound to the accepted comparisons')
    return pin


def block_key(method, group, first, stop):
    if not method.replace('-', '').isalnum():
        raise ValueError('invalid canonical method name')
    return f'native-bootstrap-{method}-{group}-{first}-{stop}'


def publish_cohort(task, cohort, blocks, *, qualification_sha256):
    method, group_text = cohort.split('/')
    group = int(group_text)
    for receipt in blocks:
        path = Path(receipt['path'])
        staging = path.parent/'staging-receipt.json'
        if digest(path) != receipt['sha256'] or digest(staging) != receipt['staging_receipt_sha256']:
            raise ValueError('native block or staging receipt changed before upload')
        key = block_key(method,group,receipt['first_draw'],receipt['stop_draw'])
        if key in task.artifacts:
            raise FileExistsError(key)
        with TemporaryDirectory(prefix='native-block-upload-',dir=path.parent) as work:
            work = Path(work)
            envelope = work/'receipt.json'
            envelope.write_text(json.dumps(dict(task=task.id,method=method,group=group,
                                                qualification_sha256=qualification_sha256,
                                                block=dict(receipt,path='block.npz')),indent=2)+'\n')
            archive = work/f'{key}.tar.gz'
            with tarfile.open(archive,'w:gz',compresslevel=2) as stream:
                for name,source in zip(MEMBERS,(path,envelope,staging),strict=True):
                    stream.add(source,arcname=name)
            if not task.upload_artifact(key,archive,wait_on_upload=True):
                raise RuntimeError(f'failed to upload verified native block {key}')
        print('NATIVE_BOOTSTRAP_BLOCK_ARCHIVED',key,flush=True)


def collect_block(client, task_id, job, runtime_sha256, draws, first, stop, resource, output):
    """Validate a registered archive and return the reopened block for aggregation."""
    from native_bootstrap_draw_shards import execution_binding, read_block

    method,group = job['canonical_method'],job['canonical_group']
    key = block_key(method,group,first,stop)
    task = client._api('tasks.get_by_id', {'task':task_id})['task']
    meta = metadata_for(task,key)
    qualification_sha256 = read_qualification(client,task,runtime_sha256)
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix='native-block-readback-',dir=output.parent) as work:
        root = Path(work)
        archive = root/'remote.tar.gz'
        tree = root/'readback'
        tree.mkdir()
        download_verified(client,meta,archive)
        with tarfile.open(archive,'r:gz') as stream:
            members = stream.getmembers()
            if len(members) != len(MEMBERS) or {m.name for m in members} != set(MEMBERS):
                raise ValueError('unexpected native block archive members')
            for member in members:
                if not member.isfile():
                    raise ValueError('native block archive requires regular files')
                with stream.extractfile(member) as source, (tree/member.name).open('xb') as dest:
                    shutil.copyfileobj(source,dest)
        envelope = json.loads((tree/'receipt.json').read_bytes())
        if (envelope['task'],envelope['method'],envelope['group']) != (task_id,method,group):
            raise ValueError('native block archive belongs to a different task or cohort')
        if envelope.get('qualification_sha256') != qualification_sha256:
            raise ValueError('native block belongs to a different qualification binding')
        receipt = envelope['block']
        binding = execution_binding(job,runtime_sha256)
        if ((receipt['first_draw'],receipt['stop_draw'],receipt['path']) != (first,stop,'block.npz')
                or receipt['execution_binding'] != binding or receipt['formal_resource_binding'] != resource):
            raise ValueError('native block differs from the admitted execution or range')
        stage_path = tree/'staging-receipt.json'
        expected = dict(method=method,group=group,manifest_sha256=resource['manifest_sha256'],
                        runtime_sha256=runtime_sha256,archive_sha256=job['archive']['sha256'],
                        native_input_set_sha256=job['native_input_set_sha256'],
                        shared_draw_plan_sha256=job['shared_draw_plan_sha256'])
        stage = json.loads(stage_path.read_bytes())
        if digest(stage_path) != receipt['staging_receipt_sha256'] or any(
                stage[k] != v for k,v in expected.items()):
            raise ValueError('native staging receipt binding differs')
        read_block(draws,dict(receipt,path=tree/'block.npz'),binding)
        verified = dict(receipt,path=str(output/'block.npz'),clearml_task=task_id,
                        clearml_archive_sha256=meta['hash'],qualification_sha256=qualification_sha256)
        (tree/'independent-readback.json').write_text(json.dumps(verified,indent=2)+'\n')
        tree.rename(output)
    return verified
