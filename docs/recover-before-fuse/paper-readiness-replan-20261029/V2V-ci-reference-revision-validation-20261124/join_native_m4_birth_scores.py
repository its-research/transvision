"""Join the M4 birth-score checks against the registered replay archives."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from collect_native_clearml import CoverageReader, OUT, metadata_for
from collect_native_m1 import ROOT, file_digest

LEGACY = ROOT / 'm4-native-birth-score-readback-0-1-2-3.json'
OUTPUT = ROOT / 'm4-native-birth-score-coverage.json'
COUNTS = ('road_residual_nodes', 'temporal_matches', 'births_with_changed_initial_score',
          'births_changed_at_threshold')


def pull_conversions(client):
    from collect_native_m1_metrics import ensure_conversion

    registry = json.loads((ROOT/'m4-conversion-dispatch.json').read_bytes())
    for batch in registry:
        groups = [g for g in batch['groups'] if g >= 4]
        if not groups:
            continue
        task = client.get_task(batch['task'])
        published = {asset['key'] for asset in task['execution'].get('artifacts', ())}
        for group in groups:
            folder = OUT/'m4'/f'cohort{group}'
            if f'm4-converted-{group}' in published:
                ensure_conversion(client, folder, group, 'M4')
                assert (folder/'independent-birth-score.json').is_file()


def join(pull=False):
    client = CoverageReader()
    if pull:
        pull_conversions(client)
    registry = json.loads((ROOT/'m4-nine-dispatch.json').read_bytes())
    producers = {group: row['task'] for row in registry for group in row['groups']}
    assert sorted(producers) == list(range(9))
    first = json.loads(LEGACY.read_bytes())
    assert first['method'] == 'M4' and first['birth_score'] == 0.3
    assert [row['group'] for row in first['cohorts']] == [0, 1, 2, 3]

    receipts = {r['group']: (r, LEGACY) for r in first['cohorts']}
    for group in range(4, 9):
        path = OUT/'m4'/f'cohort{group}'/'independent-birth-score.json'
        if path.is_file():
            receipts[group] = (json.loads(path.read_bytes()), path)

    tasks = {tid: client.get_task(tid) for tid in {row['task'] for row, _ in receipts.values()}}
    verified = []
    for group, (receipt, source) in sorted(receipts.items()):
        replay_path = OUT/'m4'/f'cohort{group}'/'independent-replay.json'
        replay = json.loads(replay_path.read_bytes())
        producer = producers[group]
        task = tasks[producer]
        archive = metadata_for(task, f'm4-{group}')
        assert task['status'] == 'completed'
        assert receipt['group'] == replay['cohort'] == group
        assert receipt['task'] == replay['task'] == producer
        assert receipt['archive_sha256'] == replay['artifact_sha256'] == archive['hash']
        assert receipt['replay_receipt_sha256'] == file_digest(replay_path)
        source_sha = file_digest(source)
        if source != LEGACY:
            converted = json.loads((replay_path.parent/'independent-conversion.json').read_bytes())
            assert converted['birth_score_receipt_sha256'] == source_sha
            assert converted['replay_archive_sha256'] == archive['hash']
        assert receipt['frames'] == replay['events'] == 1993 and replay['sequences'] == 9
        assert receipt['single_source_starts'] == replay['single_source_starts'] == (9 if group % 3 == 2 else 0)
        assert all(type(receipt[k]) is int and receipt[k] >= 0 for k in COUNTS)
        assert receipt[COUNTS[3]] <= receipt[COUNTS[2]] <= receipt[COUNTS[0]]
        verified.append(dict(receipt, receipt_sha256=source_sha))

    result = dict(method='M4', birth_score=first['birth_score'], verified=verified,
                  pending_groups=sorted(set(producers)-set(receipts)),
                  frames_verified=sum(row['frames'] for row in verified),
                  **{key:sum(row[key] for row in verified) for key in COUNTS})
    with NamedTemporaryFile(mode='w', dir=ROOT, delete=False) as out:
        out.write(json.dumps(result, indent=2)+'\n')
    Path(out.name).replace(OUTPUT)
    print(OUTPUT, len(verified), result['frames_verified'], flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pull', action='store_true', help='Read newly published conversion archives.')
    join(pull=parser.parse_args().pull)
