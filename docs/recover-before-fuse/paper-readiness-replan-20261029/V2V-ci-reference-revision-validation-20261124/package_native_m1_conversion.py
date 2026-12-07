"""Stage the exact official pose, ground truth and geometry bytes for a ClearML container."""
import json
from pathlib import Path
import tarfile

from collect_native_clearml import OUT
from package_native_recovery import SOURCE, WRAPPER
from read_native_metric_receipt import digest

DIRECTORY = Path(__file__).resolve().parent
REPO = DIRECTORY.parents[3]
POSE = DIRECTORY.parent.parent / 'V2V-original-pose-attestation-candidate-20261027'
CAL = OUT.parent / 'artifacts/v2v4real-native-official-test-actual-GT-nominal-conversion-20261011'
PACKAGE = OUT / 'native-m1-conversion-fixed-gt-inputs.tar.gz'


def build():
    pins = json.loads((POSE / 'source-pins.json').read_bytes())
    binding_path = Path(pins['binding_path'])
    assert digest(binding_path) == pins['binding_sha256']
    binding = json.loads(binding_path.read_bytes())
    spec_path = CAL / 'conversion-input.json'
    spec = json.loads(spec_path.read_bytes())
    gt = Path(spec['ground_truth_manifest']['path'])
    frames = gt.parent / 'frames.jsonl'
    assert digest(frames) == json.loads(gt.read_bytes())['frames_sha256']
    exact = (binding_path, spec_path, gt, frames, CAL / 'conversion/ground_truth.jsonl')
    source_items = (binding['projection'], spec['world_to_ego'], spec['frame_mapping'], spec['ground_truth_manifest'])
    for item in source_items:
        source = Path(item['path'])
        assert digest(source) == item['sha256']
        exact += (source,)
    temporary = PACKAGE.with_suffix('.partial')
    with tarfile.open(temporary, 'x:gz', compresslevel=2) as archive:
        for source in sorted(set(exact)):
            archive.add(source, arcname='absolute/' + source.as_posix().lstrip('/'))
        archive.add(SOURCE, arcname='absolute/' + SOURCE.as_posix().lstrip('/'))
        for source in (WRAPPER, DIRECTORY/'convert_native_m1.py', DIRECTORY/'collect_native_m1.py',
                       POSE/'source-pins.json', *sorted(POSE.glob('*.py'))):
            archive.add(source, arcname='repo/' + source.relative_to(REPO).as_posix())
    temporary.rename(PACKAGE)
    print(PACKAGE, PACKAGE.stat().st_size, digest(PACKAGE), flush=True)


if __name__ == '__main__':
    build()
