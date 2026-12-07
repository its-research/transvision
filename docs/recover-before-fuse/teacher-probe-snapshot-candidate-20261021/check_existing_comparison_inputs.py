"""Rehash preserved original inputs only. No model import or numeric replay."""
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
EXTERNAL = Path('/Volumes/Data/test/recover-before-fuse')


def verify(path, expected, size=None):
    assert path.is_file() and not path.is_symlink(), path
    h, count = hashlib.sha256(), 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            count += len(block); h.update(block)
    assert h.hexdigest() == expected and (size is None or count == size), path
    return dict(path=str(path), bytes=count, sha256=h.hexdigest())


def main():
    plan_path = HERE.parent / 'teacher-authorized-restart-20261011/four-A100-compact-20261020/plan-candidate.json'
    plan_pin = verify(plan_path, '235397f9a2fb3c3cf8f8cd068bc21f65f22d9cd36255a27f96234a379b7c4644')
    plan = json.loads(plan_path.read_bytes())
    archive_dir = EXTERNAL / 'artifacts/rbf-original-nested-cache-replay-input-readback-v1-20261001/seed3407'
    cache = archive_dir / 'cache-unpack/cache-v2'
    checkpoint = EXTERNAL / 'source-freezes/rbf-current-final-refit-CPU-full-input-and-source-gate-20261007T153150173034Z/seed3407'
    events = EXTERNAL / 'artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed3407/events.json'
    pins = {}
    for role, path in [('cache_archive', archive_dir / 'cache-v2.tar.gz'),
                       ('cache_manifest', cache / 'manifest.json'),
                       ('checkpoint', checkpoint / 'checkpoint.json'), ('events', events)]:
        pins[role] = verify(path, plan[role]['sha256'], plan[role]['bytes'])
    ck = json.loads((checkpoint / 'checkpoint.json').read_bytes())
    assert ck['weights']['path'] == 'weights.pt' and ck['seed'] == 3407
    pins['weights'] = verify(checkpoint / 'weights.pt', ck['weights']['sha256'])
    manifest = json.loads((cache / 'manifest.json').read_bytes())
    schedule = json.loads(events.read_bytes())
    assert schedule['cache_manifest_sha256'] == plan['cache_manifest']['sha256']
    assert len(schedule['events']) == 7445 and len(schedule['origin_us_by_sequence']) == 46
    assert manifest['frame_count'] == len(manifest['frames']) == 16338
    assert len(manifest['sequences']) == 46 and manifest['split'] == 'train'
    assert manifest['gt_in_cache'] is False and manifest['test_payloads_read'] is False
    rows, seen = [], set()
    for index, frame in enumerate(manifest['frames']):
        for role in ('metadata', 'arrays'):
            spec = frame[role]
            relative = Path(spec['path'])
            assert not relative.is_absolute() and '..' not in relative.parts
            assert spec['path'] not in seen
            seen.add(spec['path'])
            rows.append(verify(cache / relative, spec['sha256'], spec['bytes']))
        if (index + 1) % 4000 == 0:
            print(json.dumps(dict(verified_frames=index + 1, total_frames=len(manifest['frames']))), flush=True)
    ledger = HERE / 'comparison-cache-file-readback.json'
    with ledger.open('x') as out:
        json.dump(rows, out, indent=2); out.write('\n')
    report = dict(checked_at=datetime.now(timezone.utc).isoformat(), plan=plan_pin, input_files=pins,
                  cache_root=str(cache), checkpoint_root=str(checkpoint), events_path=str(events),
                  cache_frames=len(manifest['frames']), cache_payload_files=len(rows),
                  cache_payload_bytes=sum(r['bytes'] for r in rows), events=7445, sequences=46,
                  payload_ledger=verify(ledger, hashlib.sha256(ledger.read_bytes()).hexdigest()),
                  source_files_only_read=True, duplicated_dataset_bytes=0,
                  remote_GPU_or_CPU_runtime_admitted=False, actual_inputs_staged_for_remote_comparison=False,
                  model_loaded=False, real_event_parity_passed=False, deployment_ready=False,
                  scope='Full local byte readback of frozen teacher3407 inputs for real-event comparison; not execution or scientific acceptance.')
    with (HERE / 'comparison-input-readback.json').open('x') as out:
        json.dump(report, out, indent=2); out.write('\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'input_files'}), flush=True)


if __name__ == '__main__':
    main()
