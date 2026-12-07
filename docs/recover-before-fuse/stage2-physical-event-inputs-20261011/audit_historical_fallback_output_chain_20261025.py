"""Read-only audit of sealed output choices; never reruns or modifies replay."""
from pathlib import Path
import ast
import datetime
import hashlib
import json
import tarfile

ROOT = Path(__file__).resolve().parent
READBACK = ROOT / 'full-readback-9bd5ab6dde264728ab4b4195c63c8c21'
SOURCE = ROOT.parent / 'recovery-off-1337-diagnostic-restart-20261010/diagnostic-producer-fixture'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    assert not __import__('sys').flags.optimize
    proof = json.loads((READBACK / 'independent-byte-readback.json').read_bytes())
    meta = proof['metadata']
    archive = READBACK / 'registered-candidate.tar'
    assert archive.stat().st_size == meta['archive_bytes']
    assert sha(archive) == meta['archive_sha256']
    expected = meta['manifest']['files']
    seen, audits, contract = set(), [], None
    with tarfile.open(archive) as t:
        for member in t:
            if member.isdir():
                continue
            assert member.isfile() and member.name in expected and member.name not in seen
            raw = t.extractfile(member).read()
            spec = expected[member.name]
            assert len(raw) == member.size == spec['bytes']
            assert hashlib.sha256(raw).hexdigest() == spec['sha256']
            seen.add(member.name)
            if member.name == 'execution-contract.json':
                contract = json.loads(raw)
            elif member.name.endswith('-audit.json'):
                audits.append((member.name, json.loads(raw), spec['sha256']))
    assert seen == set(expected) and len(seen) == 94 and len(audits) == 42
    assert contract == json.loads((READBACK / 'execution-contract.json').read_bytes())
    assert contract['configuration']['state']['decision_mode'] == 'retained'
    threshold = contract['configuration']['state']['max_model_regret']
    assert threshold == .05
    source_bindings = []
    spans = {
        'persistent_component_tracking.py': [(336, 357), (374, 400)],
        'persistent_component_store.py': [(364, 404), (423, 480)],
        'persistent_forest.py': [(388, 415)],
    }
    for filename, ranges in spans.items():
        name = 'transvision/models/event_track_v2x/' + filename
        p = SOURCE / name
        assert sha(p) == contract['source_pins'][name]
        ast.parse(p.read_bytes())
        lines = p.read_text().splitlines()
        source_bindings.append(dict(path=str(p), sha256=sha(p), excerpts=[
            dict(start=a, end=b, text='\n'.join(lines[a-1:b])) for a, b in ranges]))
    rows = []
    for name, audit, digest in sorted(audits, key=lambda r: (r[0].split('/')[0], int(r[0].split('/')[1].split('-')[0]))):
        trigger = audit['proposed_model_regret_upper'] > threshold
        assert trigger == audit['global_fallback_used']
        components = audit['components']
        assert components
        cs = []
        for c in components:
            fallback = c['output_handle'] == c['fallback_handle']
            if trigger:
                assert fallback and not c['merge_restart'] and c['recovery_events'] == []
            cs.append(dict(component=c['component'], output_equals_fallback=fallback,
                           merge_restart=c['merge_restart'], recovery_records=len(c['recovery_events']),
                           predecessor_components=c['predecessors']))
        rows.append(dict(member=name, member_sha256=digest, global_fallback_used=trigger,
                         proposed_bound=audit['proposed_model_regret_upper'],
                         components=cs))
    forced = [r for r in rows if r['global_fallback_used']]
    assert len(forced) == 40
    assert sum(c['recovery_records'] for r in rows for c in r['components']) == 0
    result = dict(
        checked_at=datetime.datetime.now().astimezone().isoformat(),
        archive=dict(path=str(archive), sha256=meta['archive_sha256'], all_94_member_bytes_reverified=True),
        reader_sha256=sha(Path(__file__)), source_bindings=source_bindings,
        events=42, forced_fallback_events=40, output_recovery_records=0,
        decision_mode='retained', threshold=threshold, rows=rows,
        conclusion='All 40 post-initial events choose the stored fallback. For these non-merge components the source constructs fallback by extending the previous output with new births; the source recovery detector excludes projections already in the previous output. These sealed traces contain no output recovery witness.',
        limitations=[
            'Source-bound interpretation of sealed traces, not a fresh numerical replay or independent database ancestor reconstruction.',
            'Does not establish that no frontier branch was discovered or expanded internally.',
            'Does not prove changing threshold or budget would produce a valid recovery benefit; original inputs and budgets remain unchanged.',
            'Does not establish full F acceptance, recovery advantage, or applicability to all-legal-hamming mode.'],
        replay_rerun=False, inputs_or_budgets_changed=False,
        teacher_modified=False, full_F_accepted=False, full_A_K_accepted=False)
    output = ROOT / 'historical-fallback-output-chain-20261025.json'
    assert not output.exists()
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(report=str(output), sha256=sha(output), events=42,
                          forced_fallback_events=40, output_recovery_records=0)))


if __name__ == '__main__':
    main()
