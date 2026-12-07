"""Inspect or launch exactly one prepared local storage conversion; never retry."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / 'current-storage-series-source-aware-manifest.json'
MANIFEST_SHA = 'dfffcd653a10fbccb9988b4926c9555946742dcfb37190d2d82d5fac0a209939'
BASE = Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher1337-sequence0055-storage-preparation-20261030')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4194304), b''):
            h.update(block)
    return h.hexdigest()


def read_ref(row):
    path = Path(row['path'])
    assert path.is_file() and not any(x.is_symlink() for x in (path, *path.parents))
    assert path.stat().st_size == row['bytes'] and sha(path) == row['sha256']
    return json.loads(path.read_bytes())


def completed_storage(folder, prep, *, full_compressed_SHA=False):
    attempt = folder / 'attempt-once'
    if (attempt/'failure.json').exists():
        return dict(state='failed_preserve_no_retry', sequence=prep['sequence'])
    complete = attempt/'source-bound-lossless-storage-complete.json'
    if not complete.exists():
        attempted = attempt.exists() or (folder/'launch.json').exists()
        return dict(state='inspect_same_attempt_no_restart' if attempted else 'not_started', sequence=prep['sequence'])
    if not (attempt/'actual-exit.json').exists():
        return dict(state='await_actual_terminal_same_attempt_no_restart', sequence=prep['sequence'])
    result = json.loads(complete.read_bytes())
    exit_record = json.loads((attempt/'actual-exit.json').read_bytes())
    assert exit_record['exit_code'] == 0
    assert result['sequence'] == prep['sequence'] and result['seed'] == 1337
    assert result['source_task'] == prep['source_task']
    assert result['original_database'] == prep['database']
    assert result['storage_fidelity_only'] is True
    assert result['all_original7_files_preserved_and_SHA_unchanged'] is True
    assert result['scientific_acceptance'] is result['numeric_execution'] is False
    for stage in ['lossless-compaction','independent-original-storage-readback']:
        assert json.loads((attempt/(stage+'-exit.json')).read_bytes())['exit_code'] == 0
    independent = attempt/'independent-storage-readback.json'
    assert sha(independent) == result['independent_storage_receipt_sha256']
    proof = json.loads(independent.read_bytes())
    assert proof['all_original_witness_bytes_independently_equal'] is True
    assert proof['all_original_nonwitness_typed_tables_independently_equal'] is True
    sealed = json.loads((attempt/'sealed-compact-full-byte-readback.json').read_bytes())
    assert sealed == result['sealed']
    assert sealed['decoded_sha256'] == result['compact_sha256']
    assert sealed['decoded_bytes'] == result['compact_bytes']
    stored = attempt/('sequence'+prep['sequence']+'.compact.sqlite.gz')
    assert stored.is_file() and stored.stat().st_size == sealed['stored_bytes']
    if full_compressed_SHA:
        assert sha(stored) == sealed['stored_sha256']
    return dict(state='complete_storage_only', sequence=prep['sequence'],
                receipt=str(complete), receipt_sha256=sha(complete), stored_bytes=sealed['stored_bytes'],
                decoded_bytes=sealed['decoded_bytes'], numeric_qualified=False)


def inspect():
    assert sha(MANIFEST) == MANIFEST_SHA
    manifest = json.loads(MANIFEST.read_bytes())
    assert len(manifest['entries']) == 17
    base_prep = read_ref(manifest['baseline0055_preparation'])
    assert sha(Path(manifest['baseline0055_live_entry']['path'])) == manifest['baseline0055_live_entry']['sha256']
    baseline = completed_storage(BASE, base_prep)
    rows = {row['sequence']: row for row in manifest['entries']}
    order = manifest['execution_order_by_source_bytes_only_not_runtime_prediction']
    assert set(order) == set(rows) and len(order) == 17
    states = []
    for sid in order:
        row = rows[sid]
        prep = read_ref(row['preparation'])
        assert prep['sequence'] == sid and prep['seed'] == 1337
        assert prep['database'] == row['database'] and prep['source_receipt'] == row['source_receipt']
        assert sha(Path(row['entry']['path'])) == prep['entry_sha256'] == row['entry']['sha256']
        states.append(completed_storage(Path(row['entry']['path']).parent, prep))
    if baseline['state'] != 'complete_storage_only':
        return manifest, dict(held='baseline0055_complete_independent_storage_and_sealed_SHA_missing', baseline=baseline, states=states)
    next_sid = None
    for state in states:
        if state['state'] == 'complete_storage_only':
            continue
        if state['state'] != 'not_started':
            return manifest, dict(held='inspect_existing_storage_attempt_do_not_retry_or_skip', baseline=baseline, states=states)
        next_sid = state['sequence']
        break
    # Never launch while any other prepared case has an incomplete/failed attempt.
    if any(s['state'] not in ('complete_storage_only','not_started') for s in states):
        return manifest, dict(held='another_prepared_storage_attempt_requires_inspection', baseline=baseline, states=states)
    return manifest, dict(next_sequence=next_sid, all17_complete=next_sid is None, baseline=baseline, states=states)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute-one-storage', action='store_true')
    # New failed-attempt retry requires dedicated source-bound once dispatcher.
    args = parser.parse_args()
    manifest, result = inspect()
    result.update(new_numeric_execution=False, new_transfer=False, existing_task_mutations=0)
    if not args.execute_one_storage or result.get('held') or result.get('all17_complete'):
        print(json.dumps(result, ensure_ascii=False))
        return
    assert result.get('next_sequence') != '0005', 'Interrupted0005 retry requires dedicated specific-authority dispatcher'
    base_prep = read_ref(manifest['baseline0055_preparation'])
    completed_storage(BASE, base_prep, full_compressed_SHA=True)
    row = next(r for r in manifest['entries'] if r['sequence'] == result['next_sequence'])
    prep = read_ref(row['preparation'])
    folder = Path(row['entry']['path']).parent
    assert not (folder/'attempt-once').exists() and not (folder/'launch.json').exists()
    for pin in prep['source_pins']:
        assert sha(pin['path']) == pin['sha256']
    source = read_ref(prep['source_receipt'])
    assert source['actual_SSH_exit_code'] == 0 and source['registered_identity_before_and_after_passed'] is True
    assert source['result']['all_selected_original_member_SHA_reread'] is True
    assert shutil.disk_usage(folder).free > 2*prep['max_storage_output_bytes']+prep['free_storage_reserve_bytes']
    memory = subprocess.run(['/usr/bin/memory_pressure','-Q'], capture_output=True, text=True)
    assert memory.returncode == 0
    # This is an observation, not a new memory/CPU/thread/affinity ceiling.
    resources = dict(at=datetime.datetime.now().astimezone().isoformat(),
        memory_pressure_query=memory.stdout, external_free_bytes=shutil.disk_usage(folder).free,
        no_new_CPU_RAM_thread_affinity_GPU_limits=True)
    with (folder/'resource-prelaunch.json').open('x') as out:
        json.dump(resources, out, indent=2)
    with (folder/'launch.json').open('x') as claim:
        with (folder/'supervisor.stdout.log').open('x') as out, (folder/'supervisor.stderr.log').open('x') as err:
            child = subprocess.Popen([prep['python'],'-B','-u',row['entry']['path']], stdout=out, stderr=err,
                start_new_session=True, env=os.environ | {'PYTHONDONTWRITEBYTECODE':'1'})
        record = dict(at=datetime.datetime.now().astimezone().isoformat(), PID=child.pid,
            sequence=prep['sequence'], seed=1337, entry_sha256=prep['entry_sha256'],
            baseline0055_storage_receipt=result['baseline'], scope='local_lossless_storage_only',
            numeric_execution=False, cross_host_transfer=False, automatic_retry=False)
        json.dump(record, claim, indent=2)
        claim.write('\n')
    print(json.dumps(record, ensure_ascii=False))


if __name__ == '__main__':
    main()
