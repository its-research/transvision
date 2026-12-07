"""Stage byte-verified train identity checkpoints and their frozen scorer sources."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

from audit_native_baseline_inputs import REPO, ROOT
from collect_native_clearml import CoverageReader, OUT, metadata_for
from collect_native_m1 import download_verified
from read_native_metric_receipt import digest

BINDING = ROOT / 'native-resource-train-model-binding-readback.json'
STRICT_LOAD = ROOT / 'identity-frozen-load-readback.json'
OUTPUT = ROOT / 'native-resource-train-model-package.json'


def seed_members(row, expected_manifest, work):
    seed = row['seed']
    client = CoverageReader()
    task = client.get_task(row['task'])
    assert task['status'] == 'completed'
    archive = metadata_for(task, 'identity-training')
    assert archive['hash'] == row['training_archive_sha256']
    assert metadata_for(task, 'checkpoint')['hash'] == expected_manifest == row['checkpoint_sha256']
    historical = OUT.parent / 'remaining-seed-scorer-weight-readback-20261021' / f'seed{seed}'
    folder = work / f'seed{seed}'
    folder.mkdir()
    original = historical / 'identity-training.tar.gz'
    if not original.is_file():
        original = folder / 'identity-training.tar.gz'
        print('RESOURCE_MODEL_ARCHIVE_READ', seed, archive['content_size'], flush=True)
        download_verified(client, archive, original)
    assert original.stat().st_size == archive['content_size'] and digest(original) == archive['hash']
    pins = {'checkpoint.json': expected_manifest, 'weights.pt': row['weights_sha256']}
    with tarfile.open(original, 'r:gz') as source:
        files = {}
        for name, pin in pins.items():
            member = source.getmember('training/final/' + name)
            assert member.isfile()
            with source.extractfile(member) as stream:
                payload = stream.read()
            assert hashlib.sha256(payload).hexdigest() == pin
            files[f'models/{seed}/{name}'] = payload
    manifest = json.loads(files[f'models/{seed}/checkpoint.json'])
    assert manifest['data_split'] == 'train' and manifest['seed'] == seed and not manifest['fixture']
    assert manifest['weights'] == {'path': 'weights.pt', 'sha256': row['weights_sha256']}
    assert manifest['model_sha256'] == row['model_sha256']
    print('RESOURCE_MODEL_STAGE_COMPLETE', seed, sum(map(len, files.values())), flush=True)
    return files


def main():
    binding = json.loads(BINDING.read_bytes())
    strict = json.loads(STRICT_LOAD.read_bytes())
    assert binding['prior_model_load_readback_sha256'] == digest(STRICT_LOAD)
    assert binding['frozen_git_revision'] == strict['frozen_git_revision']
    revision = binding['frozen_git_revision']
    files = {}
    for name, pins in binding['scoring_sources'].items():
        raw = subprocess.check_output(['git', 'show', f'{revision}:{name}'], cwd=REPO)
        assert hashlib.sha256(raw).hexdigest() == pins['frozen_sha256']
        files[name] = raw
    assert len(files) == 7 and {row['seed'] for row in strict['readback']} == {1337, 2027, 3407}
    with TemporaryDirectory(dir=OUT, prefix='native-resource-models-') as work:
        with ThreadPoolExecutor(3) as pool:
            futures = [pool.submit(seed_members, row, binding['checkpoint_sha256'][str(row['seed'])], Path(work))
                       for row in strict['readback']]
            for future in futures:
                files.update(future.result())

    archive = OUT / ('native-resource-train-models-' + digest(BINDING)[:14] + '.tar.gz')
    partial = archive.with_suffix('.partial')
    with tarfile.open(partial, 'w:gz', compresslevel=3) as target:
        for name, raw in sorted(files.items()):
            entry = tarfile.TarInfo(name)
            entry.size = len(raw)
            target.addfile(entry, io.BytesIO(raw))
    members = {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}
    with tarfile.open(partial, 'r:gz') as source:
        assert set(source.getnames()) == members.keys()
        for member in source:
            assert member.isfile()
            with source.extractfile(member) as raw:
                assert hashlib.file_digest(raw, 'sha256').hexdigest() == members[member.name]
    partial.replace(archive)
    result = dict(kind='v2v_train_resource_model_package_v1', binding_sha256=digest(BINDING),
                  frozen_git_revision=revision, archive=str(archive), archive_sha256=digest(archive),
                  archive_bytes=archive.stat().st_size, members=members, isolated_runtime_executed=False)
    pending = OUTPUT.with_suffix('.partial')
    pending.write_text(json.dumps(result, indent=2) + '\n')
    pending.replace(OUTPUT)
    print(OUTPUT, flush=True)


if __name__ == '__main__':
    main()
