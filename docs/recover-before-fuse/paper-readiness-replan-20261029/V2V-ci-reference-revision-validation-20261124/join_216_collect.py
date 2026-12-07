"""Read back 216 strict joins, validate their registered sources, and publish coverage."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
from itertools import chain
import json
import os
import subprocess
import tempfile

from collect_revised_coverage import CoverageReader, JOIN_PARENT, ROOT, validate_join
from join_216_stage import REMOTE, SSH, UNITS
from prepare_control_census import digest, encoded, metadata_for, save_once

RESULTS = ROOT / 'ssh216-join-readbacks'
HOST = 'lbin-LEGION-REN7000K-26IOB'
QUARTET_PAIRS = ((75, 78), (44, 71))


def names(n):
    return (f'unit{n}-reopened-fresh-state-binding.json',
            f'unit{n}-strict-six-check-join.json', 'strict-join-summary.json')


def load_evidence(n, folder):
    def read(name):
        body = (folder / name).read_bytes()
        return json.loads(body), body

    execution, _ = read('execution.json')
    manifest, manifest_body = read('inputs.json')
    reg, _ = read_registration(n)
    assert manifest['registration'] == reg
    assert execution['unit'] == n and execution['host'] == HOST
    assert execution['input_manifest_sha256'] == digest(manifest_body)
    assert execution['registered_join_task'] == reg['task'] and execution['registered_source_sha256'] == reg['source_sha256']
    runner = (ROOT/'join_216_run.py').read_bytes()
    pair = next((units for units in QUARTET_PAIRS if n in units), None)
    if pair:
        from join_quartet_pair_216 import adapter
        runner = adapter('join_216_run.py', pair)
    assert execution['runner_sha256'] == digest(runner)
    assert execution['python'].startswith('3.12.') and (execution['numpy'], execution['scipy']) == ('1.26.4', '1.14.1')
    assert execution['mount'][1] in {'ext4', 'xfs', 'btrfs', 'zfs'}
    assert set(execution['files']) == set(names(n))
    for name, pin in execution['files'].items():
        assert digest((folder / name).read_bytes()) == pin
    return reg, manifest, execution, read


def read_registration(n):
    raw = (ROOT / f'historical-unit{n}-join-task.json').read_bytes()
    return json.loads(raw), raw


def make_entry(n, folder, revision):
    reg, _, execution, read = load_evidence(n, folder)
    proof_path = folder / names(n)[1]
    proof, raw = read(proof_path.name)
    assert proof['unit'] == n and reg['reference_sha256'] == proof['reference_sha256'] == revision
    return dict(unit=n, mode='ssh216_archive_six_check_join', template_task=reg['task'],
                host=execution['host'], database_sha256=proof['database_sha256'],
                events=proof['events'], factor_rows=proof['rows'],
                proof=str(proof_path.relative_to(ROOT)), sha256=digest(raw),
                execution_sha256=digest((folder / 'execution.json').read_bytes()))


def existing_readbacks(revision):
    result = {}
    for n in chain(UNITS, *QUARTET_PAIRS):
        folder = RESULTS / f'unit{n}'
        seal = folder / 'verified-entry.json'
        if seal.is_file():
            result[n] = make_entry(n, folder, revision)
            assert json.loads(seal.read_bytes()) == result[n]
    folder = RESULTS / 'unit26'
    if (folder / 'verified-entry.json').is_file():
        from unit26_collect_216 import make_entry as unit26_entry
        result[26] = unit26_entry(folder, revision)
        assert json.loads((folder / 'verified-entry.json').read_bytes()) == result[26]
    folder = RESULTS / 'unit8'
    if (folder / 'verified-entry.json').is_file():
        from unit8_collect_216 import make_entry as unit8_entry
        result[8] = unit8_entry(folder, revision)
        assert json.loads((folder / 'verified-entry.json').read_bytes()) == result[8]
    folder = RESULTS / 'unit77'
    if (folder / 'verified-entry.json').is_file():
        from unit77_collect_216 import make_entry as unit77_entry
        result[77] = unit77_entry(folder, revision)
        assert json.loads((folder / 'verified-entry.json').read_bytes()) == result[77]
    folder = RESULTS / 'unit35'
    if (folder / 'verified-entry.json').is_file():
        from unit35_collect_216 import make_entry as unit35_entry
        result[35] = unit35_entry(folder, revision)
        assert json.loads((folder / 'verified-entry.json').read_bytes()) == result[35]
    folder = RESULTS / 'unit80'
    if (folder / 'verified-entry.json').is_file():
        from unit80_collect_216 import make_entry as unit80_entry
        result[80] = unit80_entry(folder, revision)
        assert json.loads((folder / 'verified-entry.json').read_bytes()) == result[80]
    folder = RESULTS / 'unit62'
    if (folder / 'verified-entry.json').is_file():
        from unit62_collect_216 import make_entry as unit62_entry
        result[62] = unit62_entry(folder, revision)
        assert json.loads((folder / 'verified-entry.json').read_bytes()) == result[62]
    folder = RESULTS / 'unit68'
    if (folder / 'verified-entry.json').is_file():
        from unit68_revised_216 import make_entry as unit68_entry
        result[68] = unit68_entry(folder, revision)
        assert json.loads((folder / 'verified-entry.json').read_bytes()) == result[68]
    for n in (17, 51):
        folder = RESULTS / f'unit{n}'
        seal = folder / 'verified-entry.json'
        if seal.is_file():
            from unit17_51_join_216 import make_entry as joined_pair_entry
            result[n] = joined_pair_entry(folder, revision)
            assert json.loads(seal.read_bytes()) == result[n]
    return result


def verified_readback(n, revision, *, remote_root=REMOTE):
    from prepare_historical_join import source_ready
    folder = RESULTS / f'unit{n}'
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    remote = f'{remote_root}/unit{n}/result'
    for name in (*names(n), 'execution.json'):
        data = subprocess.check_output([*SSH, f'cat {remote}/{name}'])
        save_once(folder / name, data)
    data = subprocess.check_output([*SSH, f'cat {remote_root}/inputs/unit{n}-inputs.json'])
    save_once(folder / 'inputs.json', data)

    reg, manifest, _, read = load_evidence(n, folder)
    c = CoverageReader()
    task = c.get_task(reg['task'])
    assert task['id'] == reg['task'] and task['parent'] == reg['parent'] == JOIN_PARENT
    assert digest(task['script']['diff'].encode()) == reg['source_sha256']
    assert reg['reference_sha256'] == revision
    proof, raw = validate_join(c, n, reg, revision, True, lambda key: read(key + '.json'))
    refs = manifest['refs']
    assert len(refs) == 9 and len({(r['task'], r['key']) for r in refs}) == 9
    for ref in [reg['readback'], *proof['sources'].values(), {'task': proof['producer'], **proof['archive']}]:
        assert ref in refs
        a = metadata_for(c.get_task(ref['task']), ref['key'])
        assert a['hash'] == ref['sha256'] and a['content_size'] == ref['bytes']
    assert c.get_task(reg['readback']['task'])['status'] == 'completed'
    assert all(source_ready(c.get_task(ref['task']),n) for ref in proof['sources'].values())
    entry = make_entry(n, folder, revision)
    assert entry['sha256'] == digest(raw)
    return entry


def publish(additions, revision, *, receipt_dir=RESULTS):
    reference = ROOT / 'project-acceptance-reference.json'
    assert digest(reference.read_bytes()) == revision
    units = set(json.loads(reference.read_bytes())['units'])
    assert units == set(range(81))
    target = ROOT / 'revised-coverage-index.json'
    with reference.open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = json.loads(target.read_bytes())
        assert old['reference_sha256'] == revision and old['target_units'] == len(units)
        entries = {r['unit']: r for r in old['joined']}
        assert len(entries) == old['confirmed_units'] == len(old['joined'])
        assert set(old['pending_ids']) == units - entries.keys()
        assert all(digest((ROOT / r['proof']).read_bytes()) == r['sha256'] for r in entries.values())
        for row in additions:
            n = row['unit']
            if n in entries:
                assert all(row[k] == entries[n][k] for k in ('database_sha256', 'events', 'factor_rows'))
                continue
            assert digest((ROOT / row['proof']).read_bytes()) == row['sha256']
            if receipt_dir is not None:
                save_once(receipt_dir / f'unit{n}' / 'verified-entry.json', encoded(row))
            entries[n] = row
        assert len({r['database_sha256'] for r in entries.values()}) == len(entries)
        new = dict(old, confirmed_units=len(entries), joined=[entries[n] for n in sorted(entries)],
                   pending_ids=sorted(units - entries.keys()),
                   events=sum(r['events'] for r in entries.values()),
                   factor_rows=sum(r['factor_rows'] for r in entries.values()))
        with tempfile.NamedTemporaryFile(dir=ROOT, delete=False) as f:
            f.write(encoded(new))
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, target)
        print(new['confirmed_units'], new['events'], new['factor_rows'], flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('units', nargs='+', type=int, choices=UNITS)
    args = parser.parse_args()
    revision = digest((ROOT / 'project-acceptance-reference.json').read_bytes())
    with ThreadPoolExecutor(max_workers=2) as pool:
        entries = list(pool.map(lambda n: verified_readback(n, revision), sorted(set(args.units))))
    publish(entries, revision)


if __name__ == '__main__':
    main()
