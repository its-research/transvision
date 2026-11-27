"""Bind the existing read-only capacity census to one fully published original stage."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import subprocess
import sys
import tarfile

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
PREP = ROOT / 'future-stage-pack-preparation'
PAYLOAD = Path('/dev/shm/rbf1337-future-stage-packages-20261110')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    parser = argparse.ArgumentParser()
    parser.add_argument('sequence', choices=['0041', '0082', '0068', '0093', '0062', '0005', '0004'])
    sid = parser.parse_args().sequence
    publication = json.loads((PREP / ('publication-' + sid + '-once/complete.json')).read_bytes())
    assert publication['sequence'] == sid and publication['registered_task_status'] == 'completed'
    assert publication['full_archive_and_all_members_SHA_readback_passed'] is True
    manifest_path = PREP / ('manifest-' + sid + '.json')
    manifest = json.loads(manifest_path.read_bytes())
    assert sha(manifest_path) == publication['manifest_SHA256']
    archive = PAYLOAD / ('sequence' + sid + '-once/sequence' + sid + '-original-payload.tar')
    assert archive.stat().st_size == publication['bytes'] and sha(archive) == publication['sha256']
    pins = {row['name']: row for row in manifest['files']}
    out = PREP / ('numeric-metadata-' + sid + '-once')
    out.mkdir(exist_ok=False)
    with tarfile.open(archive, 'r:') as tar:
        names = ['first' + sid + '-complete-cache-candidate-contract.json', 'sealed.json',
                 'storage.json', 'independent_storage.json',
                 'run_first' + sid + '_complete_cache_candidate.py',
                 'preflight_first' + sid + '_complete_cache_candidate.py']
        documents = {}
        for name in names:
            raw = tar.extractfile(name).read()
            assert len(raw) == pins[name]['bytes'] and hashlib.sha256(raw).hexdigest() == pins[name]['sha256']
            with (out / name).open('xb') as stream:
                stream.write(raw)
            if name.endswith('.json'):
                documents[name] = json.loads(raw)
    contract = documents[names[0]]
    sealed = documents['sealed.json']
    independent = documents['independent_storage.json']
    assert contract['sequence_id'] == sid and contract['seed'] == 1337
    assert sealed['decoded_bytes'] == manifest['expected_decoded_scratch_bytes']
    assert independent['all_original_witness_bytes_independently_equal'] is True
    assert independent['all_original_nonwitness_typed_tables_independently_equal'] is True
    assert independent['compact_sha256'] == sealed['decoded_sha256']
    assert independent['source_sha256'] == contract['original_database']['sha256']
    original_path = ROOT / 'census_0008_output_capacity.py'
    snapshot = json.loads((ROOT / 'continuation-evidence-20261110T1153/manifest.json').read_bytes())
    assert sha(original_path) == snapshot['files'][original_path.name]['sha256']
    original = original_path.read_text()
    changes = [
        ("ARCHIVE = Path('/home/lbin/rbf0008-A100-package-preparation-20261109/original19-once/sequence0008-original-payload.tar')", 'ARCHIVE = Path(' + repr(str(archive)) + ')'),
        ("ARCHIVE_SHA = 'ef843977951f8b10ea8441b51186261a77ac99585b8acfb6ab3a788bfbf72e7e'", 'ARCHIVE_SHA = ' + repr(publication['sha256'])),
        ("SCRATCH = Path('/dev/shm/rbf0008-output-capacity-census-20261110')", "SCRATCH = Path('/dev/shm/rbf" + sid + "-output-capacity-census-20261110')"),
        ('DECODED_BYTES = 1911611392', 'DECODED_BYTES = ' + str(sealed['decoded_bytes'])),
        ("DECODED_SHA = 'f83341357f5f03949047b19ec4b2b3f8dd6ed21f19e89e4f17cfd941e84bd990'", 'DECODED_SHA = ' + repr(sealed['decoded_sha256'])),
        ("output = ROOT / '0008-output-capacity-census-once'", "output = ROOT / '" + sid + "-output-capacity-census-once'"),
        ('ARCHIVE.stat().st_size == 578181120', 'ARCHIVE.stat().st_size == ' + str(publication['bytes'])),
        ('len(members) == 20 and len({m.name for m in members}) == 20', 'len(members) == ' + str(len(pins)+1) + ' and len({m.name for m in members}) == ' + str(len(pins)+1)),
        ("'f1168bbf1bb15da95c6bdf8ae8b4ea8bafd359aafe5e9705da657e89e626a769'", repr(pins['sealed.json']['sha256'])),
        ('member.size == sealed[\'stored_bytes\'] == 577872082', 'member.size == sealed[\'stored_bytes\'] == ' + str(sealed['stored_bytes'])),
        ("'49090f7d3a0b2af061d67421318b7ab4b27a3b50612eea44c321ca3e441101e8'", repr(sealed['stored_sha256'])),
        ("meta['sequence_id'] == '0008'", "meta['sequence_id'] == '" + sid + "'"),
        ('events == 196 and labels > 0', 'events == ' + str(contract['expected_events']) + ' and labels > 0'),
        ('required_route = 578150347 + DECODED_BYTES', 'required_route = ' + str(manifest['total_bytes']) + ' + DECODED_BYTES'),
        ("sequence='0008', events=events", "sequence='" + sid + "', events=events")]
    text = original
    for before, after in changes:
        assert text.count(before) == 1, before
        text = text.replace(before, after)
    restored = text
    for before, after in reversed(changes):
        assert restored.count(after) == 1, after
        restored = restored.replace(after, before)
    assert restored == original
    compile(text, 'census_' + sid, 'exec')
    path = ROOT / ('census_' + sid + '_output_capacity.py')
    with path.open('x') as stream:
        stream.write(text)
    save(out / 'preparation.json', dict(at=datetime.datetime.now().astimezone().isoformat(), sequence=sid,
        contract_SHA256=sha(out/names[0]), stage_manifest_SHA256=sha(manifest_path),
        sealed=sealed, expected_events=contract['expected_events'], expected_factor_rows=contract['expected_factor_rows'],
        witness_count=independent['witnesses'], typed_table_count=len(independent['tables']),
        census_SHA256=sha(path), original_census_SHA256=sha(original_path),
        full_reverse_census_bytes_equal=True, original_capacity_bound_code_unchanged=True,
        numeric_oracle_called=False, Mac_SHA_or_numeric_computation=False))
    actual = subprocess.run([sys.executable, '-B', str(path)], capture_output=True, text=True)
    for name, raw in [('census.stdout.log', actual.stdout), ('census.stderr.log', actual.stderr)]:
        with (out/name).open('x') as stream:
            stream.write(raw)
    save(out/'census-client-terminal.json', dict(actual_client_exit_code=actual.returncode, automatic_retry=False))
    assert actual.returncode == 0, actual.stderr
    print(actual.stdout)


if __name__ == '__main__':
    main()
