"""Build the three missing-cohort native inputs for the private ClearML recovery worker."""
import hashlib
import json
from pathlib import Path
import tarfile
from read_native_metric_receipt import digest

OUT=Path('/Volumes/Data/test/recover-before-fuse/V2V-nine-cohort-native-evaluation')
SOURCE=OUT.parent/'artifacts/v2v4real-native-vehicle-coordinate-evaluator-code-v1-20261005/fixed-native-reference'
WRAPPER=Path(__file__).resolve().parents[4]/'tools/event_track_v2x/evaluate_v2v4real_native_vehicle.py'
PACKAGE=OUT/'clearml-native-recovery.tar.gz'
GROUPS=(2,3,8)


def build():
    cert=json.loads((Path(__file__).resolve().parent/'formal-cohort-readbacks/native-evaluator-input-readback.json').read_bytes())
    metadata={}
    with tarfile.open(PACKAGE,'x:gz',compresslevel=2) as tar:
        for role in ('interpreter','modules'):
            tar.add(OUT/'linux-runtime'/role,arcname=role)
        tar.add(SOURCE,arcname='source')
        tar.add(WRAPPER,arcname='native.py')
        for group in GROUPS:
            folder=OUT/f'cohort{group}'
            assert digest(folder/'independent-conversion.json')==cert[group]['conversion_sha256']
            receipt=json.loads((folder/'independent-conversion.json').read_bytes())
            assert receipt['converted_manifest_sha256']==digest(folder/'converted/manifest.json')
            metadata[str(group)]=dict(manifest=receipt['converted_manifest_sha256'],native=cert[group]['native_text_sha256'])
            for f in ('manifest.json','ground_truth.jsonl','predictions.jsonl','conversion-receipt.json'):
                tar.add(folder/'converted'/f,arcname=f'cohort{group}/converted/{f}')
        temp=OUT/'clearml-recovery-inputs.json'
        temp.write_text(json.dumps(metadata,indent=2)+'\n')
        tar.add(temp,arcname='inputs.json')
    proof=dict(bytes=PACKAGE.stat().st_size,sha256=digest(PACKAGE),groups=GROUPS)
    (OUT/'clearml-recovery-package.json').write_text(json.dumps(proof)+'\n')
    print(proof,flush=True)


if __name__=='__main__':
    build()
