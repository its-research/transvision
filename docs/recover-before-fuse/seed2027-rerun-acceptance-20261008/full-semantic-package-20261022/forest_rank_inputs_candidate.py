"""Read original admission inputs; retain forward references for one rank only.

No downloads, task mutations, numerical replay or scientific acceptance.
The original full-index, proofs, checkpoint and all forward bytes remain gates.
"""
import hashlib
import json
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def load_rank_inputs(plan, index_path, events_path, *, rank, world):
    if world != plan['world_size'] or not 0 <= rank < world:
        raise ValueError('rank/world mismatch')
    index_path, events_path = Path(index_path), Path(events_path)
    assert sha(index_path) == plan['numeric_reference_admission_sha256']
    index = json.loads(index_path.read_bytes())
    matching = [e for e in index['seeds'] if e['seed'] == plan['seed']]
    assert len(matching) == 1
    entry = matching[0]
    assert entry['numeric_failures'] == 0
    for name in ('training_byte_proof', 'prediction_byte_proof', 'numeric_completion'):
        assert sha(entry[name]) == entry[name + '_sha256']
    checkpoint_path = Path(entry['training_byte_proof']).parent / 'checkpoint'
    assert sha(checkpoint_path) == plan['checkpoint']['sha256']
    checkpoint = json.loads(checkpoint_path.read_bytes())
    assert checkpoint['model_sha256'] == plan['final_refit_model_sha256']
    event_bytes = events_path.read_bytes()
    assert len(event_bytes) == plan['events']['bytes']
    assert hashlib.sha256(event_bytes).hexdigest() == plan['events']['sha256']
    events = json.loads(event_bytes)
    groups = {s: [] for s in events['origin_us_by_sequence']}
    identities = set()
    for event in events['events']:
        key = (event['sequence_id'], event['event_id'])
        assert key not in identities
        identities.add(key)
        groups[event['sequence_id']].append(event)
    assert len(groups) == 46 and len(identities) == 7445
    selected = set(sorted(groups)[rank::world])
    expected = {s: [] for s in selected}
    counts = {s: 0 for s in groups}
    forward_path = Path(entry['prediction_byte_proof'])
    forward = json.loads(forward_path.read_bytes())
    readbacks = []
    for spec in plan['forward_outputs']:
        assert spec == forward['artifacts'][spec['key']]
        path = forward_path.parent / (spec['key'] + '.jsonl')
        h, size = hashlib.sha256(), 0
        with path.open('rb') as stream:
            for line in stream:
                h.update(line)
                size += len(line)
                value = json.loads(line)
                sequence = value['sequence_id']
                assert value['row'] == counts[sequence]
                counts[sequence] += 1
                if sequence in selected:
                    expected[sequence].append(value)
        assert size == spec['bytes'] and h.hexdigest() == spec['sha256']
        readbacks.append({'path': str(path), 'bytes': size, 'sha256': h.hexdigest()})
    assert all(counts.values()) and sum(counts.values()) == entry['rows']
    proof = {'seed': plan['seed'], 'rank': rank, 'world_size': world,
             'index_sha256': plan['numeric_reference_admission_sha256'],
             'events_sha256': plan['events']['sha256'], 'forward_readbacks': readbacks,
             'full_reference_rows_verified': sum(counts.values()),
             'reference_rows_by_sequence': counts,
             'selected_sequences': sorted(selected),
             'retained_reference_rows': sum(len(v) for v in expected.values()),
             'scientific_acceptance': False}
    return checkpoint, expected, events, groups, proof
