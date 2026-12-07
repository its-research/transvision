"""Verify an existing Docker save archive without loading or extracting it.

This command performs no transfer and grants no export or deletion authority.
Unsupported compression fails closed. RootFS diff IDs hash uncompressed bytes.
"""
import argparse
import bz2
import gzip
import hashlib
import io
import json
import lzma
import tarfile
from pathlib import Path, PurePosixPath


def verify(path, expected_image_id):
    expected = expected_image_id.removeprefix('sha256:')
    if len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
        raise ValueError('Expected immutable SHA256 image ID')
    with tarfile.open(path, 'r:*') as archive:
        members = {}
        for member in archive.getmembers():
            name = member.name
            parsed = PurePosixPath(name)
            if parsed.is_absolute() or '..' in parsed.parts or name in members:
                raise ValueError('Unsafe or duplicate archive path')
            if not member.isfile() and not member.isdir():
                raise ValueError('Links and special members are unsupported')
            members[name] = member

        def read_json(name):
            member = members[name]
            if not member.isfile() or member.size > 4 * 1024**2:
                raise ValueError('Invalid metadata member')
            with archive.extractfile(member) as stream:
                return stream.read()

        manifests = json.loads(read_json('manifest.json'))
        if len(manifests) != 1:
            raise ValueError('Exactly one image is required')
        manifest = manifests[0]
        config_bytes = read_json(manifest['Config'])
        if hashlib.sha256(config_bytes).hexdigest() != expected:
            raise ValueError('Config content does not match immutable image ID')
        config = json.loads(config_bytes)
        diff_ids = config['rootfs']['diff_ids']
        layers = manifest['Layers']
        if config['rootfs']['type'] != 'layers' or len(layers) != len(diff_ids):
            raise ValueError('Invalid layer inventory')
        checked = []
        for name, diff_id in zip(layers, diff_ids):
            member = members[name]
            if not member.isfile():
                raise ValueError('Layer is not a regular file')
            with archive.extractfile(member) as raw:
                stream = io.BufferedReader(raw)
                magic = stream.peek(6)[:6]
                if magic.startswith(b'\x1f\x8b'):
                    decoded, compression = gzip.GzipFile(fileobj=stream), 'gzip'
                elif magic.startswith(b'BZh'):
                    decoded, compression = bz2.BZ2File(stream), 'bzip2'
                elif magic.startswith(b'\xfd7zXZ\x00'):
                    decoded, compression = lzma.LZMAFile(stream), 'xz'
                elif magic.startswith(b'\x28\xb5\x2f\xfd'):
                    raise ValueError('zstd layer unsupported; no complete layer qualification')
                else:
                    decoded, compression = stream, 'none'
                digest, size = hashlib.sha256(), 0
                while chunk := decoded.read(4 * 1024**2):
                    digest.update(chunk)
                    size += len(chunk)
                if 'sha256:' + digest.hexdigest() != diff_id:
                    raise ValueError('Uncompressed layer diff ID mismatch: ' + name)
                checked.append({'member': name, 'compression': compression,
                                'uncompressed_bytes': size, 'diff_id': diff_id})
        return {'image_id': 'sha256:' + expected, 'layers': checked,
                'all_layer_diff_ids_verified': True,
                'image_load_roundtrip_performed': False,
                'image_executed': False, 'source_deleted': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--expected-image-id', required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.expected_image_id), indent=2))
