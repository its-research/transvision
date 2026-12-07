"""Candidate byte-bound v2 group reader. Does not grant scientific/training admission."""
import hashlib
import json
import math

SCHEMA = 'persistent_exclusive_completion_teacher_shared_probe_witness_v2'

def read_groups(path, *, expected_sha256, sequence, event_ids, feature_recipe, target_recipe):
    # Read once: parsed rows and provenance refer to the same immutable byte snapshot.
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('audit SHA mismatch')
    if len(set(event_ids)) != len(event_ids):
        raise ValueError('duplicate expected events')
    lines = raw.splitlines()
    if len(lines) != len(event_ids):
        raise ValueError('event coverage mismatch')
    groups = []
    for line, event_id in zip(lines, event_ids):
        row = json.loads(line)
        if row['kind'] != SCHEMA or row['sequence_id'] != sequence or row['event_id'] != event_id:
            raise ValueError('schema, sequence or event order mismatch')
        if row['training_trace_only'] is not True or row['offline_counterfactual_probes'] is not True:
            raise ValueError('offline teacher required')
        groups.extend(row_groups(row, feature_recipe, target_recipe))
    return {'groups': groups, 'events': len(lines), 'audit_sha256': expected_sha256,
            'priority_training_admitted': False, 'target_arithmetic_recomputed': False}


def row_groups(row, feature_recipe, target_recipe):
    for operation in row['allocation_trace']:
        record = operation['allocation_training']
        if record['feature_recipe'] != feature_recipe or record['target_recipe'] != target_recipe:
            raise ValueError('recipe mismatch')
        if record['future_or_gt_inputs'] is not False or record['labels_are_model_not_true_risk'] is not True:
            raise ValueError('target scope mismatch')
        candidates = record['candidates']
        if not 1 <= len(candidates) <= 4096:
            raise ValueError('invalid group size')
        for candidate in candidates:
            features, target = candidate['features'], candidate['target']
            if len(features) != 18:
                raise ValueError('18 features required')
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in [*features, target]):
                raise ValueError('finite numeric values required')
            if abs(target) > 1 + 1e-12:
                raise ValueError('signed bounded target required')
        yield {'features': [c['features'] for c in candidates],
               'targets': [c['target'] for c in candidates]}


def export_stream(path, output, *, expected_sha256, sequence, event_ids,
                  feature_recipe, target_recipe):
    """Publish only after all source bytes and expected events match.

    Failed partial files are preserved beside output for diagnosis. No admission
    certificate is generated; downstream independent verification is required.
    """
    import os
    import tempfile
    if output.exists() or output.is_symlink():
        raise ValueError('preserve existing output')
    if len(set(event_ids)) != len(event_ids):
        raise ValueError('duplicate expected events')
    source_hash = hashlib.sha256()
    export_hash = hashlib.sha256()
    frames = groups = labels = 0
    fd, partial = tempfile.mkstemp(prefix=output.name + '.', suffix='.partial', dir=output.parent)
    try:
        with os.fdopen(fd, 'wb') as target, path.open('rb') as source:
            for line in source:
                source_hash.update(line)
                row = json.loads(line)
                if frames >= len(event_ids):
                    raise ValueError('extra event')
                if row['kind'] != SCHEMA or row['sequence_id'] != sequence or row['event_id'] != event_ids[frames]:
                    raise ValueError('schema, sequence or event order mismatch')
                if row['training_trace_only'] is not True or row['offline_counterfactual_probes'] is not True:
                    raise ValueError('offline teacher required')
                frames += 1
                for group in row_groups(row, feature_recipe, target_recipe):
                    encoded = (json.dumps(group, separators=(',', ':'), allow_nan=False) + '\n').encode()
                    target.write(encoded)
                    export_hash.update(encoded)
                    groups += 1
                    labels += len(group['targets'])
            if frames != len(event_ids) or source_hash.hexdigest() != expected_sha256:
                raise ValueError('source hash or complete event coverage mismatch')
            target.flush()
            os.fsync(target.fileno())
        # Atomic publication, refusing an output created concurrently.
        os.link(partial, output)
        os.unlink(partial)
    except Exception as error:
        raise RuntimeError('unpublished partial preserved at ' + partial) from error
    return {'events': frames, 'groups': groups, 'labels': labels,
            'audit_sha256': source_hash.hexdigest(), 'groups_sha256': export_hash.hexdigest(),
            'priority_training_admitted': False, 'target_arithmetic_recomputed': False}
