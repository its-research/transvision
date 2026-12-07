"""Linux read-only audit-metadata census; no numerical oracle/model/witness decode.

Decode an already verified transport database into new private tmpfs scratch,
use the unchanged result-schema bound, save the report, then release only that
successful private scratch. Original archives and all failures are retained.
"""
from pathlib import Path
import datetime
import contextlib
import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import sqlite3
import sys
import tarfile

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
ARCHIVE = Path('/home/lbin/rbf0008-A100-package-preparation-20261109/original19-once/sequence0008-original-payload.tar')
ARCHIVE_SHA = 'ef843977951f8b10ea8441b51186261a77ac99585b8acfb6ab3a788bfbf72e7e'
BUNDLE = Path('/home/lbin/rbf0008-A100-optimized-bundle-preparation-20261109')
SCRATCH = Path('/dev/shm/rbf0008-output-capacity-census-20261110')
DECODED_BYTES = 1911611392
DECODED_SHA = 'f83341357f5f03949047b19ec4b2b3f8dd6ed21f19e89e4f17cfd941e84bd990'
RESERVE = 8 * 1024**3


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    sys.dont_write_bytecode = True
    output = ROOT / '0008-output-capacity-census-once'
    assert not output.exists() and not SCRATCH.exists()
    assert ARCHIVE.stat().st_size == 578181120 and sha(ARCHIVE) == ARCHIVE_SHA
    assert not any(p.is_symlink() for p in (ARCHIVE, *ARCHIVE.parents, SCRATCH, *SCRATCH.parents))
    mem = {k: int(v.split()[0]) * 1024 for k, v in
           (line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())}
    admission = dict(tmpfs_free_bytes=shutil.disk_usage('/dev/shm').free,
                     persistent_free_bytes=shutil.disk_usage(ROOT).free, MemAvailable=mem['MemAvailable'],
                     required_tmpfs_bytes=DECODED_BYTES + RESERVE + 64 * 1024**2,
                     required_memory_bytes=DECODED_BYTES + RESERVE + 64 * 1024**2,
                     original_8GiB_reserve_retained=True, new_resource_caps=False)
    assert admission['tmpfs_free_bytes'] > admission['required_tmpfs_bytes']
    assert admission['MemAvailable'] > admission['required_memory_bytes']
    output.mkdir(exist_ok=False)
    write(output / 'admission.json', admission)
    SCRATCH.mkdir(mode=0o700, exist_ok=False)
    try:
        with tarfile.open(ARCHIVE, 'r:') as archive:
            members = archive.getmembers()
            assert len(members) == 20 and len({m.name for m in members}) == 20
            assert all(m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts for m in members)
            sealed_raw = archive.extractfile('sealed.json').read()
            assert hashlib.sha256(sealed_raw).hexdigest() == 'f1168bbf1bb15da95c6bdf8ae8b4ea8bafd359aafe5e9705da657e89e626a769'
            sealed = json.loads(sealed_raw)
            assert sealed['decoded_bytes'] == DECODED_BYTES and sealed['decoded_sha256'] == DECODED_SHA
            member = archive.getmember('sample/sequence-0.compact.sqlite.gz')
            assert member.size == sealed['stored_bytes'] == 577872082
            data = archive.extractfile(member)
            digest = hashlib.sha256()
            for block in iter(lambda: data.read(4 * 1024**2), b''):
                digest.update(block)
            assert digest.hexdigest() == sealed['stored_sha256'] == '49090f7d3a0b2af061d67421318b7ab4b27a3b50612eea44c321ca3e441101e8'
            data.close()
            db_path = SCRATCH / 'capacity-input.sqlite'
            count = 0
            digest = hashlib.sha256()
            with gzip.GzipFile(fileobj=archive.extractfile(member), mode='rb') as source, db_path.open('xb') as target:
                for block in iter(lambda: source.read(4 * 1024**2), b''):
                    count += len(block)
                    assert count <= DECODED_BYTES
                    digest.update(block)
                    target.write(block)
                target.flush()
                os.fsync(target.fileno())
            assert count == DECODED_BYTES and digest.hexdigest() == DECODED_SHA == sha(db_path)
            db_path.chmod(0o444)
        manifest_path = BUNDLE / 'optimized-source-manifest.json'
        assert sha(manifest_path) == '819cc9b86108e2e3e0c16935d3dcf4d1960a8792e6a8db44351769ab562d59ba'
        manifest = json.loads(manifest_path.read_bytes())
        helper = BUNDLE / 'readonly0087_stream_capacity_census_prepared.py'
        expected = manifest['files'][helper.name]
        assert sha(helper) == expected['sha256'] and helper.stat().st_size == expected['bytes']
        spec = importlib.util.spec_from_file_location('unchanged_output_row_bound', helper)
        capacity = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(capacity)
        labels = upper = events = 0
        with contextlib.closing(sqlite3.connect(db_path.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
            meta = {k: json.loads(v) for k, v in db.execute('SELECT k,v FROM meta')}
            assert meta['sequence_id'] == '0008'
            for ordinal, payload in db.execute('SELECT ordinal,audit FROM events ORDER BY ordinal'):
                assert ordinal == events
                audit = json.loads(payload)
                for selection in audit['allocation_trace']:
                    training = selection['allocation_training']
                    for record in training['candidates']:
                        upper += capacity.row_bound(labels, record, training['causal_search_context'], meta['config'])
                        labels += 1
                events += 1
        assert events == 196 and labels > 0
        assert sha(db_path) == DECODED_SHA and sha(ARCHIVE) == ARCHIVE_SHA
        required_after_decode = 2 * upper + 1024**3 + RESERVE
        # A hypothetical tmpfs route must also retain the sequence stage and
        # decoded scratch, and still needs execution/isolation admission.
        required_route = 578150347 + DECODED_BYTES + required_after_decode
        result = dict(at=datetime.datetime.now().astimezone().isoformat(), sequence='0008', events=events,
                      candidates=labels, per_stream_upper_bound_bytes=upper,
                      original_overlay_required_free_after_decode=required_after_decode,
                      stage_scratch_outputs_and_reserve_required_bytes=required_route,
                      tmpfs_free_at_admission=admission['tmpfs_free_bytes'],
                      tmpfs_whole_route_capacity_would_pass=admission['tmpfs_free_bytes'] > required_route,
                      persistent_free_at_admission=admission['persistent_free_bytes'],
                      persistent_output_capacity_would_pass=admission['persistent_free_bytes'] > required_after_decode,
                      archive_SHA256=ARCHIVE_SHA, decoded_SHA256=DECODED_SHA,
                      helper_SHA256=sha(helper), bound_conditional_on_frozen_numeric_result_schema=True,
                      numeric_oracle_called=False, witness_payloads_decoded=False, model_executed=False,
                      execution_route_changed=False, real_numerical_admission=False,
                      all_original_inputs_preserved=True, failed_evidence_deleted=False)
        write(output / 'capacity-result.json', result)
        # Only our new, byte-verified temporary copy is removed after success.
        db_path.unlink()
        SCRATCH.rmdir()
        write(output / 'terminal.json', dict(status='completed', private_verified_scratch_released=True,
              original_archive_preserved=True, result_SHA256=sha(output / 'capacity-result.json'),
              real_numerical_execution=False))
        print(json.dumps(result))
    except BaseException as exc:
        write(output / 'failure.json', dict(error_type=type(exc).__name__, error=str(exc),
              failed_private_scratch_retained=True, automatic_retry=False, real_numerical_execution=False))
        raise


if __name__ == '__main__':
    main()
