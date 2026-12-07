"""Local, byte-preserving reference staging. No upload or experiment launch."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def regular(path):
    path = Path(path).absolute()
    if any(p.is_symlink() for p in (path, *path.parents)) or not path.is_file():
        raise ValueError('Reference must be a regular file without symlink ancestors')
    return path


def prepare(inventory_path, output):
    inventory_path = regular(inventory_path)
    inventory_sha = digest(inventory_path)
    inventory = json.loads(inventory_path.read_bytes())
    rows = inventory['files']
    assert inventory['all_reference_bytes_read_and_SHA_verified'] is True
    assert len(rows) == inventory['reference_file_count'] == 10
    assert len({row['original_path'] for row in rows}) == len(rows)
    assert len({row['role'] for row in rows}) == len(rows)
    assert sum(row['bytes'] for row in rows) == inventory['reference_bytes']
    output = Path(output).absolute()
    assert not output.exists()
    assert not any(p.is_symlink() for p in (output, *output.parents))
    assert output.parent.is_dir()
    assert shutil.disk_usage(output.parent).free > inventory['reference_bytes'] + 1024 * 1024
    output.mkdir()
    mapping = []
    for ordinal, row in enumerate(rows):
        source = regular(row['original_path'])
        assert source.stat().st_size == row['bytes'] and digest(source) == row['sha256']
        # Generated names cannot escape the staging root. Historical paths stay data.
        member = f'reference-{ordinal:02d}.bin'
        target = output / member
        with source.open('rb') as src, target.open('xb') as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        assert target.stat().st_size == row['bytes'] and digest(target) == row['sha256']
        assert digest(source) == row['sha256']
        mapping.append(dict(row, member=member))
    assert digest(inventory_path) == inventory_sha
    manifest = dict(kind='teacher3407-reference-relocation-v1', seed=3407,
                    inventory_sha256=inventory_sha, files=mapping,
                    reference_bytes=inventory['reference_bytes'],
                    all_staged_bytes_read_back=True, remote_execution_admitted=False,
                    target_verification_executed=False, scientific_acceptance=False)
    with (output / 'manifest.json').open('x') as stream:
        json.dump(manifest, stream, indent=2)
        stream.write('\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.inventory, args.output)
    print(json.dumps(dict(output=str(args.output.absolute()),
                          files=len(result['files']), bytes=result['reference_bytes'],
                          all_staged_bytes_read_back=result['all_staged_bytes_read_back'])))
