"""Discover missing member hashes only under a known complete archive SHA anchor."""
from pathlib import PurePosixPath
import gzip
import hashlib
import tarfile
import time
from stream_original_archive_selected_sequence_wire import CountingReader, BLOCK

NAMES = {'audit.jsonl','plan.json','predictions.jsonl','receipt.json',
         'resources.json','sequence-0.sqlite','timings.json'}


def contract(inventory):
    rows = inventory['files']
    expected = {r['name']:r for r in rows}
    assert expected and len(expected)==len(rows)
    ranks,dirs,groups = set(),set(),{}
    for name,row in expected.items():
        p = PurePosixPath(name)
        assert not p.is_absolute() and str(p)==name and '..' not in p.parts and '\\' not in name
        assert len(p.parts)==3 and p.parts[0].startswith('rank-')
        assert p.parts[1].isdecimal() and len(p.parts[1])==4
        assert p.name in NAMES
        assert type(row['bytes']) is int and row['bytes']>=0
        if 'sha256' in row:
            assert type(row['sha256']) is str and len(row['sha256'])==64
            assert all(c in '0123456789abcdef' for c in row['sha256'])
        ranks.add(p.parts[0]);dirs.update((p.parts[0],str(p.parent)))
        groups.setdefault(p.parts[1],set()).add(p.name)
    assert len(ranks)==1 and all(group==NAMES for group in groups.values())
    assert sum(r['bytes'] for r in rows)==inventory['unpacked_file_bytes']
    assert len(rows)+len(dirs)==inventory['members']
    assert type(inventory['archive_bytes']) is int and inventory['archive_bytes']>0
    pin = inventory['archive_sha256']
    assert type(pin) is str and len(pin)==64 and all(c in '0123456789abcdef' for c in pin)
    return expected,dirs


def discover(stream, inventory, progress=lambda row:None):
    expected,dirs = contract(inventory)
    start = last = time.monotonic()
    seen,seen_dirs,files = set(),set(),[]
    def on_read(count):
        nonlocal last
        if time.monotonic()-last>=30:
            progress({'phase':'original_member_SHA_discovery','compressed_bytes':count,
                'expected_archive_bytes':inventory['archive_bytes'],'completed_file_members':len(seen),
                'wall_seconds':time.monotonic()-start,'numeric_execution':False})
            last = time.monotonic()
    reader = CountingReader(stream,inventory['archive_bytes'],on_read)
    with gzip.GzipFile(fileobj=reader,mode='rb') as decoded:
        with tarfile.open(fileobj=decoded,mode='r|',ignore_zeros=True) as tar:
            for member in tar:
                name = member.name.rstrip('/') if member.isdir() else member.name
                p = PurePosixPath(name)
                assert not p.is_absolute() and str(p)==name and '..' not in p.parts and '\\' not in name
                if member.isdir():
                    assert name in dirs and name not in seen_dirs
                    seen_dirs.add(name)
                    continue
                assert member.isfile() and name in expected and name not in seen
                row = expected[name]
                assert member.size==row['bytes']
                h = hashlib.sha256();count = 0
                source = tar.extractfile(member)
                for block in iter(lambda:source.read(BLOCK),b''):
                    count += len(block)
                    assert count<=row['bytes']
                    h.update(block)
                assert count==row['bytes']
                if 'sha256' in row:
                    assert h.hexdigest()==row['sha256']
                seen.add(name)
                files.append({'name':name,'bytes':count,'sha256':h.hexdigest()})
                progress({'phase':'original_member_SHA_established','member':name,
                    'bytes':count,'sha256':h.hexdigest(),'completed_file_members':len(seen),
                    'numeric_execution':False})
        for trailing in iter(lambda:decoded.read(BLOCK),b''):
            assert not trailing.strip(b'\0')
    while reader.read(BLOCK):pass
    assert reader.count==inventory['archive_bytes'] and reader.h.hexdigest()==inventory['archive_sha256']
    assert seen==set(expected) and seen_dirs==dirs
    return {'archive_sha256':reader.h.hexdigest(),'archive_bytes':reader.count,
        'unpacked_file_bytes':sum(r['bytes'] for r in files),
        'members':len(files)+len(dirs),'files':sorted(files,key=lambda r:r['name']),
        'all_registered_original_archive_bytes_SHA_verified':True,
        'member_SHA_established_from_verified_registered_archive':True,
        'existing_historical_member_SHA_if_present_verified':True,
        'all_member_names_sizes_types_and_directories_verified':True,
        'whole_archive_registration_before_after_recheck_still_required':True,
        'payload_files_extracted_or_rewritten':False,'extracted_bytes':0,
        'wall_seconds':time.monotonic()-start,'scientific_acceptance':False,
        'numeric_execution':False,'source_deleted':False}
