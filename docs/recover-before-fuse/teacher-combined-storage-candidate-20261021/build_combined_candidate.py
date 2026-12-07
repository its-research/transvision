"""Compose previously checked storage changes against the deployed frozen tree."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SNAP = HERE.parent / 'teacher-probe-snapshot-candidate-20261021'
ENC = HERE.parent / 'teacher-witness-encoding-candidate-20261021'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write_exact(path, raw):
    if path.exists():
        assert path.read_bytes() == raw, str(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as f:
            f.write(raw)


def main():
    binding_path = SNAP / 'full-runtime-source-binding.json'
    binding = json.loads(binding_path.read_text())
    pins = json.loads((ENC / 'candidate-source-record.json').read_text())
    relative = 'transvision/models/event_track_v2x/'
    changes = {
        relative + 'exclusive_teacher_probe_witness.py': SNAP / 'exclusive_teacher_probe_witness.py',
        relative + 'compact_teacher_probe_witness.py': ENC / 'compact_teacher_probe_witness.py',
        relative + 'compact_witness_storage.py': ENC / 'compact_witness_storage.py'}
    for filename, key in [('compact_teacher_probe_witness.py', 'teacher'), ('compact_witness_storage.py', 'storage')]:
        assert sha((SNAP / 'runtime-original' / relative / filename).read_bytes()) == pins['original_' + key + '_sha256']
        assert sha((ENC / filename).read_bytes()) == pins['candidate_' + key + '_sha256']
    rows = []
    for row in binding['files']:
        name = row['path']
        original = (SNAP / 'runtime-original' / name).read_bytes()
        snapshot = (SNAP / 'runtime-candidate' / name).read_bytes()
        assert sha(original) == row['original_sha256'] and sha(snapshot) == row['candidate_sha256']
        candidate = changes[name].read_bytes() if name in changes else original
        for variant, raw in [('original', original), ('candidate', candidate)]:
            if name.endswith('.py'):
                compile(raw, name, 'exec')
            write_exact(HERE / ('runtime-' + variant) / name, raw)
        rows.append({'path': name, 'original_sha256': sha(original), 'candidate_sha256': sha(candidate),
                     'original_bytes': len(original), 'candidate_bytes': len(candidate)})
    assert {r['path'] for r in rows if r['original_sha256'] != r['candidate_sha256']} == set(changes)
    entry_pins = {}
    for name in ['run_event_comparison_side.py', 'compare_event_outputs.py']:
        raw = (SNAP / name).read_bytes()
        write_exact(HERE / name, raw)
        entry_pins[name] = sha(raw)
    result = {'checked_at': datetime.now(timezone.utc).isoformat(),
              'source_archive': binding['source_archive'], 'bootstrap_sha256': binding['bootstrap_sha256'],
              'parent_binding_sha256': sha(binding_path.read_bytes()),
              'encoding_candidate_record_sha256': sha((ENC / 'candidate-source-record.json').read_bytes()),
              'files': rows, 'candidate_changed_files': sorted(changes), 'comparison_entries': entry_pins,
              'python_files_per_variant': sum(r['path'].endswith('.py') for r in rows),
              'all_remaining_original_source_bytes_preserved': True,
              'scientific_computation_executed': False, 'teacher_modified': False,
              'full_event_parity': False, 'deployment_ready': False}
    write_exact(HERE / 'full-runtime-source-binding.json', (json.dumps(result, indent=2) + '\n').encode())
    print(json.dumps({k: v for k, v in result.items() if k != 'files'}), flush=True)


if __name__ == '__main__':
    main()
