"""Prepare a source-bound index-24 join on Linux; do not execute it."""
from pathlib import Path
import copy
import datetime
import hashlib
import importlib.util
import json
import sys


ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
CURRENT = Path('/home/lbin/rbf0094-cache8-collection-20261110')
OLD = Path('/home/lbin/rbf0094-index24-preparation-20261109')
PREP = Path('/home/lbin/rbf-approved0094-Linux-collection-preparation-20261106')
CID = '83e0342296fe30d6adb1977d48bb4b2a51fa4d0269a6271c6d79833665fb4c66'
CANONICAL_OLD = '/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/0094-index-join-on112-20261109'
CANONICAL_NEW = CANONICAL_OLD.replace('20261109', '20261110')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, content):
    with path.open('x') as stream:
        if isinstance(content, str):
            stream.write(content)
        else:
            json.dump(content, stream, indent=2)
            stream.write('\n')


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    assert ROOT.is_dir()
    old_adapter = Path('/home/lbin/rbf0040-index23-preparation-20261106/local_collection_transport_adapter_prepared.py')
    assert sha(old_adapter) == 'e97cfc74614485485371f2da4e3e966785b52ac6a4f39f68ff77e26b03e6fdbc'
    adapter_text = old_adapter.read_text()
    old_branch = "if proof['sequence']=='0040':"
    new_branch = "if proof['sequence'] in ('0040', '0094'):"
    assert adapter_text.count(old_branch) == 1
    changed = adapter_text.replace(old_branch, new_branch)
    assert changed.replace(new_branch, old_branch) == adapter_text
    compile(changed, 'local_collection_transport_adapter_0094.py', 'exec')
    adapter = ROOT / 'local_collection_transport_adapter_0094.py'
    save(adapter, changed)
    spec = importlib.util.spec_from_file_location('prepared_transport_adapter', adapter)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    positive = []
    rejected = []
    for sid in ('0040', '0094'):
        valid = dict(sequence=sid, actual_container_exit_code=0,
                     actual_local_collection_exit_code=0, legacy_SSH_transport_used=False,
                     source_stream_proof_SHA='a' * 64)
        module.transport_gate(valid)
        positive.append(sid)
        for key, value in [('actual_SSH_exit_code', 0), ('actual_container_exit_code', 1),
                           ('actual_container_exit_code', False), ('actual_local_collection_exit_code', 1),
                           ('actual_local_collection_exit_code', False), ('legacy_SSH_transport_used', True),
                           ('source_stream_proof_SHA', 'invalid')]:
            bad = copy.deepcopy(valid)
            bad[key] = value
            try:
                module.transport_gate(bad)
            except (AssertionError, KeyError):
                rejected.append(dict(sequence=sid, key=key, value=value))
            else:
                raise AssertionError(('invalid transport metadata accepted', sid, key, value))
    module.transport_gate(dict(sequence='0037', actual_container_exit_code=0, actual_SSH_exit_code=0))
    positive.append('legacy0037')
    for bad in [dict(sequence='0037', actual_container_exit_code=0, actual_local_collection_exit_code=0),
                dict(sequence='0037', actual_container_exit_code=0, actual_SSH_exit_code=1)]:
        try:
            module.transport_gate(bad)
        except (AssertionError, KeyError):
            rejected.append(bad)
        else:
            raise AssertionError('unsupported legacy transport metadata accepted')

    original = OLD / 'join0094_source_bound_index24_prepared.py'
    assert sha(original) == 'c7cdedec2d794a0273962a21698e5c22092ea63e584dd8a594381875eeb4b369'
    text = original.read_text()
    verifier = CURRENT / 'verify_source7.py'
    substitutions = [
        ('for key in ("source7","collection","external"):', 'for key in ("source7","collection","external","client"): '),
        (str(old_adapter), str(adapter)),
        ('e97cfc74614485485371f2da4e3e966785b52ac6a4f39f68ff77e26b03e6fdbc', sha(adapter)),
        ('OUT=P/"0094-index-join-on112-20261109"', 'OUT=P/"0094-index-join-on112-20261110"'),
        ('source=PREP/"source7-approved-once/complete-source-seven.json"', 'source=Path(' + repr(str(CURRENT / 'source7-once/complete-source-seven.json')) + ')'),
        ('proof=PREP/"final-collection-on112-after-source7-once/first0094-complete-source-target-factor-readback.json"', 'proof=Path(' + repr(str(CURRENT / 'final-collection-on112-once/first0094-complete-source-target-factor-readback.json')) + ')'),
        ('8abe032106a97911ef6fb04503e5000bbbf03e1e67394a8f01baf1c5ad206bd0', CID),
        ('VERIFIER=PREP/"verify0094_original7_stream_prepared.py"', 'VERIFIER=Path(' + repr(str(verifier)) + ')'),
        ('08df2eede758f52f2d4e8a5e5d5026f96b4cc4ed114c5af70892f643b529ff18', sha(verifier)),
        ('external=PREP/"external-preservation-once/saved-external-full-SHA-proof.json"', 'external=Path(' + repr(str(CURRENT / 'external-preservation-once/saved-external-full-SHA-proof.json')) + ')'),
        ('original1337-twentyfour-targets-twentyfour-factors-current-source-join-20261109.json', 'original1337-twentyfour-targets-twentyfour-factors-current-source-join-20261110.json'),
    ]
    for old, new in substitutions:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    anchor = 'assert s["exact_EOF"] is True\n'
    extra = '''assert p["source_stream_proof_SHA"] == sha(source)
client = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110/source-client-closure.json')
assert sha(client) == args.client_SHA256
closure = json.loads(client.read_bytes())
assert type(closure['actual_client_exit_code']) is int and closure['actual_client_exit_code'] == 0
assert closure['source_before_metadata'] == closure['source_after_metadata']
assert closure['source_metadata_stable'] is True and closure['original_client_session_id'] == 23985
assert closure['source7_proof_SHA256'] == sha(source)
assert closure['source_before_metadata'] and len(closure['source_before_metadata']) == 7
assert closure['Mac_SHA_or_numeric_computation'] is False
'''
    assert text.count(anchor) == 1
    text = text.replace(anchor, anchor + extra)
    reverted = text.replace(extra, '')
    for old, new in reversed(substitutions):
        assert reverted.count(new) == 1, new
        reverted = reverted.replace(new, old)
    assert reverted == original.read_text()
    compile(text, 'join0094_cache8_index24.py', 'exec')
    entry = ROOT / 'join0094_cache8_index24.py'
    save(entry, text)

    plan = json.loads((OLD / 'index24-mount-plan-prepared.json').read_text())
    previous_collection = str(PREP / 'final-collection-on112-after-source7-once')
    current_collection = str(CURRENT / 'final-collection-on112-once')
    for mount in plan['mounts']:
        mount['destination'] = mount['destination'].replace(CANONICAL_OLD, CANONICAL_NEW)
        mount['source'] = mount['source'].replace(previous_collection, current_collection)
        if mount['readonly'] is False:
            assert mount['source'] == str(OLD / 'output')
            mount['source'] = str(ROOT / 'index24-output')
    plan['mounts'] += [dict(source=str(ROOT), destination=str(ROOT), readonly=True),
                       dict(source=str(CURRENT), destination=str(CURRENT), readonly=True)]
    plan.update(at=datetime.datetime.now().astimezone().isoformat(), entry=str(entry),
                entry_SHA256=sha(entry), new_output=CANONICAL_NEW,
                actual_runtime_SHA_arguments_required=['source7', 'collection', 'external', 'client'],
                original_source_transfer_attempts_used=1,
                formal_join_executed=False,
                successful_numeric_container_id=CID)
    assert [m['destination'] for m in plan['mounts'] if not m['readonly']] == [CANONICAL_NEW]
    save(ROOT / '0094-index24-mount-plan.json', plan)
    proof = dict(at=datetime.datetime.now().astimezone().isoformat(),
                 original_wrapper_SHA256=sha(original), prepared_wrapper_SHA256=sha(entry),
                 only_source_container_collection_and_transport_bindings_changed=True,
                 additional_actual_client_closure_and_source_proof_match_required=True,
                 reverse_binding_substitutions_byte_identical=True,
                 original_audit_body_and_join_algorithm_unchanged=True,
                 transport_positive_controls=positive, transport_negative_controls=rejected,
                 prepared_adapter_SHA256=sha(adapter), source_verifier_SHA256=sha(verifier),
                 all_prior_mounts_readonly=True, new_output_only_writable=True,
                 source_transfer_repeated=False, numeric_execution=False, index_updated=False)
    save(ROOT / '0094-index24-preparation.json', proof)
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
