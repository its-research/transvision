"""Package the three train-only pair cohorts and their admitted annotation source."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

from collect_native_clearml import OUT

REPO = Path(__file__).resolve().parents[4]
ARTIFACTS = OUT.parent / 'artifacts'
BRIDGE = ARTIFACTS / 'v2v4real-motion-contract-and-9d-bridge-20261006T155046228454Z'
LABELS = ARTIFACTS / 'v2v4real-full-train-identity-label-signed-native-campaign-20261006T161036701541Z'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    acceptance = LABELS / 'independent/acceptance-receipt.json'
    specs = {}
    target = OUT / 'native-pair-train-inputs.tar.gz'
    temporary = target.with_suffix('.partial')
    with tarfile.open(temporary, 'x:gz', compresslevel=1) as archive:
        for root in ('transvision', 'tools/event_track_v2x'):
            for source in (REPO / root).rglob('*.py'):
                archive.add(source, arcname=source.relative_to(REPO).as_posix())
        for source, name in ((acceptance, 'acceptance.json'),
                             (LABELS / 'candidate/candidate-receipt.json', 'candidate.json'),
                             (LABELS / 'candidate/source-labels.jsonl', 'source-labels.jsonl')):
            archive.add(source, arcname='labels/' + name)
        for seed in (1337, 2027, 3407):
            cache = BRIDGE / f'train-seed{seed}/cache'
            manifest = cache / 'manifest.json'
            assert json.loads(manifest.read_bytes())['split'] == 'train'
            archive.add(cache, arcname=f'cache-{seed}')
            specs[str(seed)] = dict(seed=seed, cache=f'cache-{seed}', cache_sha256=sha(manifest),
                                    label_acceptance_sha256=sha(acceptance))
            print('PAIR_PACKAGE_STEP', seed, len(specs), 3, flush=True)
        content = json.dumps(specs).encode()
        entry = tarfile.TarInfo('pair-inputs.json')
        entry.size = len(content)
        archive.addfile(entry, io.BytesIO(content))
    temporary.rename(target)
    print(target, target.stat().st_size, flush=True)


if __name__ == '__main__':
    main()
