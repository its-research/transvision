import json,tarfile
from pathlib import Path
from package_native_recovery import OUT
D=Path(__file__).resolve().parent;REPO=D.parents[3]
base=OUT.parent/'artifacts/v2v4real-motion-contract-and-9d-bridge-20261006T155046228454Z'
runs=json.loads((REPO/'docs/recover-before-fuse/v2v-full-replay-inputs-20261011/bound-run-composition-20261021/composed-runs.json').read_text())['runs']
specs=[]
with tarfile.open(OUT/'native-m1.tar.gz','x:gz',compresslevel=1) as tar:
    for path in (REPO/'transvision').rglob('*.py'):tar.add(path,arcname=str(path.relative_to(REPO)))
    for path in (REPO/'tools/event_track_v2x').glob('*.py'):tar.add(path,arcname=str(path.relative_to(REPO)))
    for path in (REPO/'tests/event_track_v2x').glob('*.py'):tar.add(path,arcname=str(path.relative_to(REPO)))
    tar.add(D/'run_native_m1.py',arcname='run_native_m1.py')
    for seed in (1337,2027,3407):
        tar.add(base/f'official_test-seed{seed}/cache',arcname=f'cache-{seed}')
        cmd=json.loads((base/f'official_test-seed{seed}-bridge-command.json').read_text())
        get=lambda key:cmd[cmd.index(key)+1]
        for role in ('calibration','calibration-receipt'):tar.add(get('--'+role),arcname=f'{seed}-{role}.json')
        for r in runs:
            if r['seed']!=seed or r['split']!='official_test':continue
            index=len(specs);schedule=Path(r['schedule']['path'].replace('/Users/lbin/transvision',str(REPO)))
            tar.add(schedule,arcname=f'schedule-{index}.jsonl')
            specs.append(dict(cache=f'cache-{seed}',cache_sha256=r['cache_manifest']['sha256'],
                calibration=f'{seed}-calibration.json',calibration_sha256=get('--calibration-sha256'),
                receipt=f'{seed}-calibration-receipt.json',receipt_sha256=get('--calibration-receipt-sha256'),
                schedule=f'schedule-{index}.jsonl',schedule_sha256=r['schedule']['sha256']))
    f=OUT/'m1-inputs.json';f.write_text(json.dumps(specs));tar.add(f,arcname='inputs.json')
print('packaged',flush=True)
