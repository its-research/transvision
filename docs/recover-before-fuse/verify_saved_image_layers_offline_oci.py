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
        config_sha = hashlib.sha256(config_bytes).hexdigest()
        identity_kind = 'configuration_digest'
        identity_chain = []
        if config_sha != expected:
            # Containerd image stores can identify an OCI index rather than config.
            # Bind the exact expected digest through all metadata descriptors.
            index = json.loads(read_json('index.json'))
            roots = index.get('manifests', [])
            if index.get('schemaVersion') != 2 or len(roots) != 1:
                raise ValueError('Exactly one OCI root descriptor is required')
            if roots[0].get('digest') != 'sha256:' + expected:
                raise ValueError('OCI root does not match immutable image ID')
            visited, matches = set(), []
            def descriptor(desc, metadata=False):
                digest = desc.get('digest', '')
                if (not digest.startswith('sha256:') or len(digest) != 71 or
                        any(c not in '0123456789abcdef' for c in digest[7:])):
                    raise ValueError('Invalid descriptor digest')
                name = 'blobs/sha256/' + digest[7:]
                member = members[name]
                if (not member.isfile() or type(desc.get('size')) is not int or
                        member.size != desc['size']):
                    raise ValueError('Descriptor size or member mismatch')
                if not metadata:
                    return name
                data = read_json(name)
                if hashlib.sha256(data).hexdigest() != digest[7:]:
                    raise ValueError('Descriptor content digest mismatch')
                return name, json.loads(data)
            def visit(desc, depth=0):
                if depth > 8 or len(visited) >= 64:
                    raise ValueError('OCI graph limit exceeded')
                name, node = descriptor(desc, metadata=True)
                if name in visited:
                    raise ValueError('Repeated or cyclic OCI metadata descriptor')
                visited.add(name)
                identity_chain.append({'digest': desc['digest'], 'size': desc['size'],
                                       'media_type': desc.get('mediaType')})
                media = desc.get('mediaType')
                if node.get('schemaVersion') != 2 or node.get('mediaType') != media:
                    raise ValueError('OCI descriptor media type mismatch')
                if media == 'application/vnd.oci.image.index.v1+json':
                    children = node.get('manifests', [])
                    if not children:
                        raise ValueError('Empty OCI index')
                    for child in children:
                        visit(child, depth + 1)
                elif media == 'application/vnd.oci.image.manifest.v1+json':
                    config_name, _ = descriptor(node['config'], metadata=True)
                    layer_names = [descriptor(layer) for layer in node['layers']]
                    if config_name == manifest['Config'] and layer_names == manifest['Layers']:
                        matches.append(name)
                else:
                    raise ValueError('Unsupported OCI metadata media type')
            visit(roots[0])
            if len(matches) != 1:
                raise ValueError('Docker save view must match exactly one OCI manifest')
            identity_kind = 'OCI_index_or_manifest_digest'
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
                'identity_kind': identity_kind, 'identity_chain': identity_chain,
                'configuration_sha256': config_sha,
                'image_load_roundtrip_performed': False,
                'image_executed': False, 'source_deleted': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--expected-image-id', required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.expected_image_id), indent=2))
