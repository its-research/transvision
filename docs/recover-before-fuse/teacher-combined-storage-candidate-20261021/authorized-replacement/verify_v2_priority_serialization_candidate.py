"""Independent v2 serialization comparison only; never grants training admission."""
import hashlib
import json
import math


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(audit_path, groups_path, *, audit_sha256, groups_sha256,
           sequence, event_ids, feature_recipe, target_recipe):
    require(digest(audit_path) == audit_sha256, 'audit bytes changed')
    require(digest(groups_path) == groups_sha256, 'group bytes changed')
    require(len(event_ids) == len(set(event_ids)), 'duplicate expected events')
    count = labels = frames = 0
    with audit_path.open('rb') as audit, groups_path.open('rb') as groups:
        for line in audit:
            row = json.loads(line)
            require(frames < len(event_ids), 'extra audit event')
            require(row['kind'] == 'persistent_exclusive_completion_teacher_shared_probe_witness_v2', 'v2 audit required')
            require(row['sequence_id'] == sequence and row['event_id'] == event_ids[frames], 'event identity/order differs')
            require(row['training_trace_only'] is True and row['offline_counterfactual_probes'] is True, 'offline teacher required')
            frames += 1
            for operation in row['allocation_trace']:
                record = operation['allocation_training']
                require(record['feature_recipe'] == feature_recipe and record['target_recipe'] == target_recipe, 'recipe differs')
                require(record['future_or_gt_inputs'] is False and record['labels_are_model_not_true_risk'] is True, 'target scope differs')
                candidates = record['candidates']
                raw = groups.readline()
                require(bool(raw), 'missing exported group')
                group = json.loads(raw)
                require(set(group) == {'features', 'targets'}, 'unexpected exported fields')
                require(1 <= len(candidates) <= 4096, 'invalid candidate count')
                require(len(group['features']) == len(group['targets']) == len(candidates), 'candidate coverage differs')
                for index, candidate in enumerate(candidates):
                    features = group['features'][index]
                    target = group['targets'][index]
                    require(isinstance(features, list) and len(features) == 18, '18 features required')
                    require(all(type(v) in (int, float) and math.isfinite(v) for v in [*features, target]), 'finite numeric export required')
                    require(abs(target) <= 1 + 1e-12, 'signed target outside bounds')
                    require(features == candidate['features'] and target == candidate['target'], 'feature/target value or order changed')
                count += 1
                labels += len(candidates)
        require(frames == len(event_ids), 'missing audit event')
        require(groups.read() == b'', 'extra exported groups')
    require(digest(audit_path) == audit_sha256 and digest(groups_path) == groups_sha256, 'inputs mutated during comparison')
    return {'events': frames, 'groups': count, 'labels': labels,
            'exact_export_features_and_targets_verified': True,
            'priority_training_admitted': False, 'checkpoint_scores_verified': False,
            'teacher_target_arithmetic_verified': False}
