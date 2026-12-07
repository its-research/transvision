"""Candidate: invoke original frozen dispatcher with explicit repaired training gate.

Default original CLI is read-only; --execute additionally needs human approval.
Original source_gate, input gates, duplicate prevention and resource checks remain.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from qualified_training_priority import qualified_replacements

HERE = Path(__file__).resolve().parent
ORIGINAL = Path('/Volumes/Data/test/recover-before-fuse/source-freezes/rbf-seen-val-bound-forest-native-registered-URL-GPU-v2-20261007/submit_rbf_seen_val_bound_forest_native_route_v2.py')
ORIGINAL_SHA = '1498f5ae024a9267691ba996062488727cfc97b8ccc632236d182bdb9bbfba64'



def A100_choices(snapshot, api, jobs, dry_reserved=()):
    candidates, fleet = snapshot(api, jobs, dry_reserved)
    workers = {w['id']: w for w in fleet['workers']}
    candidates = [c for c in candidates if c['world_size'] in (4, 8)
                  and c['eligible_workers']
                  and all('A100' in workers[w]['id'].upper() for w in c['eligible_workers'])]
    return candidates, fleet


def main():
    manifest = json.loads((HERE / 'candidate-manifest.json').read_bytes())
    for name, expected in [('qualified_training_priority.py', manifest['source_sha256']), ('dispatch_candidate.py', manifest['dispatch_wrapper_sha256'])]:
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Candidate source changed: ' + name)
    if '--execute' in sys.argv:
        approval_path = HERE / 'explicit-execution-approval.json'
        if not approval_path.is_file():
            raise RuntimeError('Failed continuation retry requires explicit user approval; none recorded')
        approval = json.loads(approval_path.read_bytes())
        if approval.get('human_approved') is not True or approval.get('candidate_manifest_sha256') != hashlib.sha256((HERE / 'candidate-manifest.json').read_bytes()).hexdigest():
            raise RuntimeError('Approval does not bind this candidate')
    if hashlib.sha256(ORIGINAL.read_bytes()).hexdigest() != ORIGINAL_SHA:
        raise RuntimeError('Original frozen dispatcher changed')
    spec = importlib.util.spec_from_file_location('original_seen_val_dispatch', ORIGINAL)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    original.source_gate()
    original.native_v2_training_priority = lambda Task: qualified_replacements(Task, manifest['evidence_pins'])
    original_snapshot = original.snapshot
    original.snapshot = lambda api, jobs, dry_reserved=(): A100_choices(original_snapshot, api, jobs, dry_reserved)
    original.main()


if __name__ == '__main__':
    main()
