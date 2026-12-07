"""Explicit authorized replacement lineage gate; no task creation or retry."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1337, 2027, 3407)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def qualified_replacements(Task, pins):
    """Fresh Task reads plus pinned lineage/qualification; returns pending items."""
    for path, digest in pins.items():
        require(sha(path) == digest, 'Evidence changed: ' + path)
    lineage = json.loads((ROOT / 'SPD-seen-val-old-to-repaired-training-lineage-current.json').read_bytes())
    accepted = json.loads((ROOT / 'SPD-seen-val-replacement-training-priority-evidence-current.json').read_bytes())
    require({r['seed'] for r in lineage['cohorts']} == set(SEEDS), 'Incomplete lineage')
    require({r['seed'] for r in accepted['cohorts']} == set(SEEDS), 'Incomplete qualification')
    pending = []
    for seed in SEEDS:
        old = next(r for r in lineage['cohorts'] if r['seed'] == seed)
        new = next(r for r in accepted['cohorts'] if r['seed'] == seed)
        require(old['replacement_task'] == new['task_id'], 'Task lineage mismatch')
        require(old['replacement_input'] == new['input_bundle'], 'Input lineage mismatch')
        require(old['replacement_semantic_identity'] == new['semantic_training_identity'], 'Semantic lineage mismatch')
        require(old['old_input_to_authorized_repair_chain_joined'] is True, 'Unqualified repair lineage')
        require(sha(old['old_receipt_path']) == old['old_receipt_sha256'], 'Old gate evidence changed')
        require(sha(new['qualification_path']) == new['qualification_sha256'], 'Qualification changed')
        q = json.loads(Path(new['qualification_path']).read_bytes())
        require(q['task_id'] == new['task_id'] and q['checkpoint_sha256'] == new['checkpoint_sha256'], 'Checkpoint mismatch')
        require(q['registered_bytes_and_full_forward_accepted'] is True and q['selection_and_full_refit_metadata_verified'] is True, 'Incomplete checkpoint acceptance')
        require(q['numeric_failed_rows'] == 0 and q['sequence_count'] == 32 and q['atol'] == q['rtol'] == 1e-4, 'Numeric acceptance mismatch')
        t = Task.get_task(task_id=new['task_id'])
        t.reload()
        p = t.get_parameters()
        require(p.get('General/semantic_training_identity') == new['semantic_training_identity'], 'Cloud semantic mismatch')
        require(p.get('General/recipe_sha256') == new['recipe_sha256'], 'Cloud recipe mismatch')
        if str(t.status) not in ('completed', 'closed', 'published'):
            pending.append(dict(seed=seed, task_id=t.id, status=str(t.status)))
    return pending
