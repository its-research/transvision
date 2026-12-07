"""Bind five unchanged original gate receipts before semantic runtime imports.

This only establishes byte identity. The original gate assertions and a fresh
cloud task check remain required; this does not accept any replay database.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath

ROLES = {'gate', 'action_gate', 'own_gate', 'feature_gate', 'capacity_gate'}


def verify(root, manifest_path, manifest_sha256):
    raw = Path(manifest_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest_sha256:
        raise ValueError('gate manifest SHA mismatch')
    manifest = json.loads(raw)
    rows = manifest['files']
    if len(rows) != 5 or {r['role'] for r in rows} != ROLES:
        raise ValueError('all five original gate roles required')
    base = Path(root).absolute()
    if any(p.is_symlink() for p in (base, *base.parents)):
        raise ValueError('symlink gate root')
    seen = set()
    total = 0
    for row in rows:
        relative = PurePosixPath(row['bundle_relative_path'])
        if relative.is_absolute() or '..' in relative.parts or relative.as_posix() in seen:
            raise ValueError('unsafe or duplicate gate path')
        if str(PurePosixPath('/Volumes/Data/test/recover-before-fuse') / relative) != row['path']:
            raise ValueError('original gate namespace changed')
        seen.add(relative.as_posix())
        path = base / relative
        if any(p.is_symlink() for p in (path, *path.parents)) or not path.is_file():
            raise ValueError('missing or symlink gate receipt')
        if type(row['bytes']) is not int or row['bytes'] < 0 or path.stat().st_size != row['bytes']:
            raise ValueError('gate receipt size mismatch')
        with path.open('rb') as stream:
            data = stream.read(row['bytes'] + 1)
        if len(data) != row['bytes'] or hashlib.sha256(data).hexdigest() != row['sha256']:
            raise ValueError('gate receipt SHA mismatch')
        total += len(data)
    if total != manifest['total_bytes']:
        raise ValueError('gate receipt total mismatch')
    return {'verified_roles': sorted(ROLES), 'verified_files': 5,
            'verified_bytes': total, 'gate_receipt_bytes_bound': True,
            'original_gate_assertions_executed': False,
            'fresh_cloud_gate_verified': False, 'scientific_acceptance': False}
