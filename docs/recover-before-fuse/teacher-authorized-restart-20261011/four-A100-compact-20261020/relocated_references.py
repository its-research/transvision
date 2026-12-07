"""Resolve historical reference names to an independently pinned local bundle."""
import json
from pathlib import Path

from prepare_target_reference_bundle import digest, regular


class RelocatedReferences:
    def __init__(self, directory, inventory_path, inventory_sha256):
        self.directory = Path(directory).absolute()
        inventory_path = regular(inventory_path)
        if digest(inventory_path) != inventory_sha256:
            raise ValueError('Inventory SHA mismatch')
        inventory = json.loads(inventory_path.read_bytes())
        manifest_path = regular(self.directory / 'manifest.json')
        manifest = json.loads(manifest_path.read_bytes())
        if manifest['inventory_sha256'] != inventory_sha256:
            raise ValueError('Bundle inventory identity mismatch')
        expected = inventory['files']
        actual = manifest['files']
        if len(expected) != len(actual) or len(expected) != inventory['reference_file_count']:
            raise ValueError('Incomplete reference set')
        self.mapping = {}
        members = set()
        for original, staged in zip(expected, actual):
            if {k: staged[k] for k in original} != original:
                raise ValueError('Reference identity differs from pinned inventory')
            member = staged['member']
            if not isinstance(member, str) or Path(member).name != member or member in ('', '.', '..'):
                raise ValueError('Unsafe member name')
            if member in members or original['original_path'] in self.mapping:
                raise ValueError('Duplicate reference mapping')
            members.add(member)
            self.mapping[original['original_path']] = dict(original, path=self.directory / member)
        self.verify()

    def resolve(self, original_path, expected_sha256):
        row = self.mapping[str(original_path)]
        if row['sha256'] != expected_sha256:
            raise ValueError('Caller reference SHA differs from pinned inventory')
        path = regular(row['path'])
        if path.stat().st_size != row['bytes'] or digest(path) != expected_sha256:
            raise ValueError('Staged reference bytes differ')
        return path

    def verify(self):
        for original, row in self.mapping.items():
            self.resolve(original, row['sha256'])
