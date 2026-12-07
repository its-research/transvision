"""Build local repair recipes only after exact full-byte transport readback.
No ClearML mutations, task creation, enqueueing, or experiment execution.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEPLOYMENT = ROOT.parent / 'v2v-native-training-3090-deployment-20261011'

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()

def main():
    audit = json.loads((DEPLOYMENT / 'registered-input-transport-audit.json').read_text())
    readbacks = {r['input_owner']: r for r in audit.get('resumable_full_byte_verification', [])}
    registrations = {r['task']: r for r in audit['inputs']}
    old = json.loads((DEPLOYMENT / 'submission.json').read_text())
    source = ROOT / 'native_identity_v2_transport_candidate.py'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    scope = json.loads((ROOT / 'source-scope-audit.json').read_text())
    assert source_hash == scope['candidate_source_sha256']
    jobs = []
    probes = []
    for original in old['jobs']:
        recipe = dict(original['recipe'])
        spec = recipe['input_bundle']
        proof = readbacks[spec['task']]
        registration = registrations[spec['task']]
        assert proof.get('registered_bytes_match') is True
        assert proof['sha256'] == registration['sha256'] == spec['sha256']
        assert proof['bytes'] == registration['size'] == spec['bytes']
        cached = Path(proof['local_cache'])
        cached_hash = hashlib.sha256()
        with cached.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b''):
                cached_hash.update(block)
        assert cached.stat().st_size == spec['bytes'] and cached_hash.hexdigest() == spec['sha256']
        with cached.open('rb') as stream:
            prefix = stream.read(4096)
        assert len(prefix) == 4096
        transport = dict(input_owner=spec['task'], input_key=spec['key'],
                         registered_url=registration['registered_url'],
                         candidate_url=proof['candidate_url'], sha256=spec['sha256'],
                         bytes=spec['bytes'], full_byte_readback_sha256=proof['sha256'])
        recipe.update(consumer_sha256=source_hash, input_transport=transport)
        invariant = dict(recipe)
        invariant.pop('input_transport')
        invariant['consumer_sha256'] = original['recipe']['consumer_sha256']
        assert invariant == original['recipe']
        jobs.append(dict(seed=original['seed'], failed_parent_task=original['task_id'],
                         recipe=recipe, recipe_sha256=hashlib.sha256(canonical(recipe)).hexdigest()))
        probes.append(dict(seed=original['seed'], input_bundle=spec, input_transport=transport,
                           prefix_sha256=hashlib.sha256(prefix).hexdigest()))
    result = dict(kind='local_transport_repair_candidates_not_submitted', jobs=jobs,
                  transport_audit_sha256=hashlib.sha256((DEPLOYMENT / 'registered-input-transport-audit.json').read_bytes()).hexdigest(),
                  same_3090_container_connectivity_verified=False,
                  new_retry_authorization_received=False, submitted=False,
                  scientific_acceptance=False)
    output = ROOT / 'candidate-recipes.json'
    assert not output.exists(), 'Preserve prior candidate; inspect differences before replacing'
    output.write_text(json.dumps(result, indent=2) + '\n')
    manifest = canonical(dict(jobs=probes))
    (ROOT / 'input-route-probe-manifest.json').write_bytes(manifest)
    (ROOT / 'input-route-probe-binding.json').write_text(json.dumps(dict(
        source_sha256=hashlib.sha256((ROOT / 'input_route_probe.py').read_bytes()).hexdigest(),
        manifest_sha256=hashlib.sha256(manifest).hexdigest(), submitted=False,
        no_task_creation_or_enqueue_in_preparation=True), indent=2) + '\n')
    print(output)

if __name__ == '__main__':
    main()
