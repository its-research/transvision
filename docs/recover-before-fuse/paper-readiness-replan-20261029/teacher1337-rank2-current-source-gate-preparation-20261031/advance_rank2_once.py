"""Inspect or start one original rank2 lossless storage attempt after the prior17.

Default is read-only. This never launches numerical acceptance or retries a case.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess

HERE = Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher1337-rank2-five-source-bound-storage-preparation-20261030T1435')
P = HERE.parent
CURRENT_READER = Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher1337-current17-collector-origin-reconciliation-20261031T134616/read_current_storage_index.py')
CURRENT_READER_SHA = 'b06f209f1712ee309fc12ff9df282f338f31f3754e477a75bc039c7757267e2d'
CURRENT_INDEX_SHA = '826b09fc94b2ac24d88624b90ccf982916686b23d823b11245fe0550b662f60c'
MANIFEST = HERE/'source-bound-storage-preparation.json'
MANIFEST_SHA = '5e008a190f9a119742518d811b9c8456e53ffb042a365d8ae2b9fb58b3912259'
UPSTREAM = P/'teacher1337-remaining17-local-storage-preparation-20261030T075419'
OLD_ADVANCER_SHA = '9caec4ce3c4f791c8081a59a82853fe1e38ee0cc865776b138d54b53e78d7e76'
OLD_COLLECTOR_SHA = '66f986c3276b2bf8ac039fe2ef77f3405cc0bc8f9b8ecdf5bc8dc086575eb58d'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(path, expected, name):
    assert sha(path) == expected
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def old_helpers():
    return module(UPSTREAM/'advance_one_local_storage_once.py', OLD_ADVANCER_SHA, 'original_storage_helpers')


def read_ref(pin):
    return old_helpers().read_ref(pin)


def completed_storage(folder, prep, *, full_compressed_SHA=False):
    return old_helpers().completed_storage(folder, prep, full_compressed_SHA=full_compressed_SHA)


def upstream_gate():
    # The current18 index retains all original17 terminal/final collectors and
    # the separately authorized0005 directory-only replacement. Changed file
    # identities were bound by complete byte SHA, never inferred from stats.
    reader = module(CURRENT_READER, CURRENT_READER_SHA, 'current_source18_predecessor')
    current = reader.admit(CURRENT_INDEX_SHA)
    if not current['admitted']:
        return dict(ready=False, reason='current17_final_source_index_not_admitted', current_source=current)
    assert current['all18_original_final_collectors_required']
    assert current['current18_file_identities_equal_complete_SHA_index']
    assert current['source_maps_not_rewritten']
    return dict(ready=True, prior_complete_collections=17, baseline_collections=1,
                original_current_identities_checked=True, current_source=current)


def inspect():
    assert sha(MANIFEST) == MANIFEST_SHA
    manifest = json.loads(MANIFEST.read_bytes())
    assert len(manifest['entries']) == 5
    authority = read_ref(manifest['human_series_authority'])
    assert authority['approved'] and authority['direct_human_message_received']
    rows = sorted(manifest['entries'], key=lambda r: (r['database']['bytes'], r['sequence']))
    assert {r['sequence'] for r in rows} == {'0002', '0023', '0036', '0054', '0070'}
    states = []
    for row in rows:
        prep = read_ref(row['preparation'])
        assert prep['sequence'] == row['sequence'] and prep['database'] == row['database']
        assert prep['source_task'] == authority['source_task']
        assert row['sequence'] in authority['remaining_sequences']
        assert sha(row['entry']['path']) == row['entry']['sha256'] == prep['entry_sha256']
        states.append(completed_storage(Path(row['entry']['path']).parent, prep))
    gate = upstream_gate()
    result = dict(upstream=gate, states=states, new_numeric_execution=False,
                  new_transfer=False, existing_task_mutations=0)
    if not gate['ready']:
        return manifest, dict(result, held='prior17_terminal_and_full_collection_required')
    if any(x['state'] not in ('complete_storage_only', 'not_started') for x in states):
        return manifest, dict(result, held='inspect_existing_attempt_no_retry_or_skip')
    todo = next((x for x in states if x['state'] == 'not_started'), None)
    return manifest, dict(result, next_sequence=todo['sequence'] if todo else None,
                          all5_complete=todo is None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--execute-one-storage', action='store_true')
    args = ap.parse_args()
    manifest, result = inspect()
    if not args.execute_one_storage or result.get('held') or result.get('all5_complete'):
        print(json.dumps(result))
        return
    row = next(r for r in manifest['entries'] if r['sequence'] == result['next_sequence'])
    prep = read_ref(row['preparation'])
    folder = Path(row['entry']['path']).parent
    assert not any(x.is_symlink() for x in (folder, *folder.parents))
    assert not (folder/'attempt-once').exists() and not (folder/'launch.json').exists()
    source = read_ref(prep['source_receipt'])
    assert source['actual_SSH_exit_code'] == 0 and source['registered_identity_before_and_after_passed']
    assert source['result']['all_selected_original_member_SHA_reread']
    for pin in prep['source_pins']:
        assert sha(pin['path']) == pin['sha256']
    free = shutil.disk_usage(folder).free
    assert free > 2*prep['max_storage_output_bytes'] + prep['free_storage_reserve_bytes']
    memory = subprocess.run(['/usr/bin/memory_pressure', '-Q'], capture_output=True, text=True)
    assert memory.returncode == 0
    with (folder/'resource-prelaunch.json').open('x') as stream:
        json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(), external_free_bytes=free,
                       memory_pressure_query=memory.stdout, no_new_resource_caps=True), stream, indent=2)
    with (folder/'launch.json').open('x') as claim:
        with (folder/'supervisor.stdout.log').open('x') as out, (folder/'supervisor.stderr.log').open('x') as err:
            child = subprocess.Popen([prep['python'], '-B', '-u', row['entry']['path']],
                                     stdout=out, stderr=err, start_new_session=True,
                                     env=os.environ | {'PYTHONDONTWRITEBYTECODE': '1'})
        record = dict(at=datetime.datetime.now().astimezone().isoformat(), PID=child.pid,
                      sequence=prep['sequence'], seed=1337, entry_sha256=prep['entry_sha256'],
                      upstream=result['upstream'], scope='local_lossless_storage_only',
                      numeric_execution=False, cross_host_transfer=False, automatic_retry=False)
        json.dump(record, claim, indent=2)
        claim.write('\n')
    print(json.dumps(record))


if __name__ == '__main__':
    main()
