"""Seal independently converted M1 predictions for the official evaluator."""
import argparse
import io
import json
from pathlib import Path
import tarfile

from collect_native_clearml import OUT
from read_native_metric_receipt import digest
from verify_native_staging import expected


def package(groups):
    root = OUT / 'm1'
    destination = root / ('formal-inputs-' + '-'.join(map(str, groups)) + '.tar.gz')
    temporary = destination.with_suffix('.partial')
    records = {}
    with tarfile.open(temporary, 'x:gz', compresslevel=2) as tar:
        for group in groups:
            cohort = root / f'cohort{group}'
            converted = cohort / 'converted'
            proof_path = cohort / 'independent-conversion.json'
            proof = json.loads(proof_path.read_bytes())
            manifest_sha = digest(converted / 'manifest.json')
            assert proof['group'] == group and proof['frames'] == 1993 and proof['sequences'] == 9
            assert proof['converted_manifest_sha256'] == manifest_sha
            assert proof['predictions_sha256'] == digest(converted / 'predictions.jsonl')
            assert proof['ground_truth_sha256'] == digest(converted / 'ground_truth.jsonl')
            predictions, objects = expected(converted, 'predictions')
            gt, labels = expected(converted, 'ground_truth')
            assert objects == proof['objects'] and labels == 31419
            records[str(group)] = dict(manifest=manifest_sha, native={**gt, **predictions},
                                       conversion_sha256=digest(proof_path), replay_sha256=proof['replay_archive_sha256'])
            for name in ('manifest.json', 'predictions.jsonl', 'ground_truth.jsonl', 'conversion-receipt.json'):
                tar.add(converted / name, arcname=f'cohort{group}/converted/{name}')
            print(f'M1_NATIVE_PACKAGE_STEP {group} {len(records)} {len(groups)}', flush=True)
        data = json.dumps(records, sort_keys=True).encode()
        member = tarfile.TarInfo('inputs.json')
        member.size = len(data)
        tar.addfile(member, io.BytesIO(data))
    temporary.rename(destination)
    print(json.dumps(dict(path=str(destination), sha256=digest(destination), groups=groups)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('groups', type=int, choices=range(9), nargs='+')
    args = parser.parse_args()
    groups = sorted(set(args.groups))
    if len(groups) < 2:
        parser.error('a worker batch requires at least two distinct cohorts')
    package(groups)
