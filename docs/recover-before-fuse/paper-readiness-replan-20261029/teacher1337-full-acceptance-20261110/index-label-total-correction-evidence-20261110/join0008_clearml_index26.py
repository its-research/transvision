"""Join one independently collected ClearML sequence after the sealed index25.

All hashes and report checks run on Linux. This does not execute numerical
oracles, create tasks, or invent Docker/SSH terminal values for ClearML.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import importlib.util
import json
import sys

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
P = Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029')
OUT = P / '0008-clearml-index-join-on112-20261110'
COLLECTION = ROOT / '0008-clearml-complete-readback-once'
PRIOR_NAME = 'original1337-twentyfive-targets-twentyfive-factors-current-source-join-20261110.json'
PRIOR = P / '0010-composite-index-join-on112-20261110' / PRIOR_NAME
INDEX_NAME = 'original1337-twentysix-targets-twentysix-factors-current-source-join-20261110.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def prior25():
    """Require the actual preceding terminal and external complete readback."""
    index = ROOT / 'index25-output' / PRIOR_NAME
    prior = load(index)
    assert prior['full_scoped_qualified_sequences'] == 25
    assert prior['full_scoped_qualified_events'] == 3549
    assert prior['full_scoped_qualified_labels'] == 2726785
    assert prior['factor_qualified_rows'] == 91631
    assert {'0094', '0010'}.issubset(prior['full_scoped_qualified_sequence_ids'])
    assert '0008' not in prior['full_scoped_qualified_sequence_ids']
    terminal = load(ROOT / '0010-index25-terminal.json')
    assert terminal['state']['Status'] == 'exited'
    assert type(terminal['state']['ExitCode']) is int and terminal['state']['ExitCode'] == 0
    assert terminal['state']['OOMKilled'] is False
    manifest_path = ROOT / '0010-index25-archive-manifest.json'
    manifest = load(manifest_path)
    assert manifest['members']['index25/' + PRIOR_NAME]['sha256'] == sha(index)
    external_path = ROOT / 'index25-external-preservation-once/saved-external-full-SHA-proof.json'
    external = load(external_path)
    assert external['external_saved_archive_and_all_members_full_SHA_passed_on112'] is True
    assert external['exact_EOF'] is True and external['phase'] == 'index25'
    assert external['expected_manifest_SHA256'] == sha(manifest_path)
    assert external['archive_SHA256'] == manifest['archive_SHA256']
    return dict(index_path=str(index), index_SHA256=sha(index),
                external_preservation_SHA256=sha(external_path), qualified_sequences=25)


def collection_paths():
    return dict(source7=COLLECTION / 'original-seven-independent-readback.json',
                collection=COLLECTION / '0008-ClearML-complete-source-target-factor-readback.json',
                external=ROOT / '0008-external-preservation-once/saved-external-full-SHA-proof.json',
                client=ROOT / '0008-collection-client-terminal.json')


def collection_closed():
    paths = collection_paths()
    source, proof, external, client = [load(paths[n]) for n in ('source7', 'collection', 'external', 'client')]
    assert proof['sequence'] == '0008' and proof['ClearML_task_status'] == 'completed'
    assert proof['source_stream_proof_SHA'] == sha(paths['source7'])
    assert proof['complete_registered_readback_SHA256'] == sha(COLLECTION / 'complete-registered-output-readback.json')
    assert proof['stage_complete_readback_SHA256'] == sha(COLLECTION / 'original-stage-complete-readback.json')
    assert type(client['actual_collection_client_exit_code']) is int and client['actual_collection_client_exit_code'] == 0
    assert type(client['actual_session_id']) is int and client['actual_session_id'] > 0
    assert client['ClearML_task_id'] == proof['ClearML_task_id']
    assert client['collected_receipt_SHA256'] == sha(paths['collection'])
    assert client['collector_SHA256'] == sha(ROOT / 'collect_0008_clearml.py') == '031fb7b4996210ffaaa6a5a35974166d020b73acc921f8f08b909d821a98b9d1'
    assert client['Mac_SHA_or_numeric_computation'] is False
    manifest_path = ROOT / '0008-collection-archive-manifest.json'
    manifest = load(manifest_path)
    assert external['external_saved_archive_and_all_members_full_SHA_passed_on112'] is True
    assert external['exact_EOF'] is True and external['phase'] == 'collection'
    assert external['expected_manifest_SHA256'] == sha(manifest_path)
    assert external['archive_SHA256'] == manifest['archive_SHA256']
    for key, name in [('collection', 'collection/0008-ClearML-complete-source-target-factor-readback.json'),
                      ('source7', 'collection/original-seven-independent-readback.json'),
                      ('client', 'control/0008-collection-client-terminal.json')]:
        assert manifest['members'][name]['sha256'] == sha(paths[key])
    return {key:sha(path) for key, path in paths.items()}


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser()
    for key in ['prior', 'source7', 'collection', 'external', 'client']:
        parser.add_argument('--' + key + '-SHA256', required=True)
    args = parser.parse_args()
    assert all(len(v) == 64 and all(c in '0123456789abcdef' for c in v) for v in vars(args).values())
    predecessor = prior25()
    assert sha(PRIOR) == predecessor['index_SHA256'] == args.prior_SHA256
    pins = collection_closed()
    assert all(pin == getattr(args, key + '_SHA256') for key, pin in pins.items())
    assert sha(P / 'join_collected_teacher1337_receipt.py') == '1c383068fb8e9f4ff9241c58e72f7ade2b9b14d8461f40b9c18de10156429dd3'
    assert sha(P / 'audit_collected_teacher1337_receipt.py') == 'abdf59f097b1e12a351762557938cb86ecfe565cc815340df169c32e39a8079f'
    sys.path.insert(0, str(P))
    import join_collected_teacher1337_receipt as original
    path = ROOT / 'clearml_collection_transport_adapter.py'
    assert sha(path) == '2a765f4ba79078152939b0127eee33c4ecd546d3e29e8c82fd742fa9d860d4c9'
    spec = importlib.util.spec_from_file_location('explicit_clearml_transport', path)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    adapter_proof = adapter.install(original.audit, P / 'audit_collected_teacher1337_receipt.py')
    prior = original.checked_prior(PRIOR, args.prior_SHA256)
    paths = collection_paths()
    proof = load(paths['collection'])
    canonical = copy.deepcopy(proof)
    canonical['target_report'] = str(OUT / 'readback/output/verification/sequence-numeric-result.json')
    canonical['path_mapping_only_original_collection'] = dict(path=str(paths['collection']), sha256=pins['collection'])
    restored = copy.deepcopy(canonical)
    restored['target_report'] = proof['target_report']
    del restored['path_mapping_only_original_collection']
    assert restored == proof
    save(OUT / 'formal-index-join-once.json', dict(actual_proof_SHA256=vars(args), predecessor=predecessor,
          ClearML_task_id=proof['ClearML_task_id'], automatic_retry=False))
    receipt = OUT / 'source-bound-path-mapped-ClearML-receipt.json'
    save(receipt, canonical)
    save(OUT / 'ClearML-collection-metadata-audit.json', original.audit.audit(receipt))
    result = original.joined_index(prior, receipt)
    row = next(r for r in result['rows'] if r['sequence'] == '0008')
    row.update(original_collection_receipt=canonical['path_mapping_only_original_collection'],
               collection_protocol=proof['transport_kind'], ClearML_task_id=proof['ClearML_task_id'],
               original7_registered_source_proof=dict(path=str(paths['source7']), sha256=pins['source7']),
               Mac_current_files_SHA_checked=False)
    result.update(supersedes_current_index=str(PRIOR), supersedes_current_index_SHA=args.prior_SHA256,
                  original_checked_prior_unmodified=True, original_joined_index_unmodified=True,
                  original_audit_unmodified=False, explicit_ClearML_transport_adapter=adapter_proof,
                  only_new_receipt_target_path_mapped=True)
    assert result['full_scoped_qualified_sequences'] == 26 and result['remaining_target_sequences'] == 20
    assert result['full_scoped_qualified_events'] == prior['full_scoped_qualified_events'] + 196 == 3745
    assert result['full_scoped_qualified_labels'] == prior['full_scoped_qualified_labels'] + proof['teacher_model_improvement_labels']
    assert result['factor_qualified_rows'] == prior['factor_qualified_rows'] + 10579 == 102210
    before = {r['sequence']:r for r in prior['rows']}
    assert all(row == before[row['sequence']] for row in result['rows'] if row['sequence'] != '0008')
    assert result['full46_accepted'] is False and result['priority_training_admitted'] is False
    assert result['full_A_K_complete'] is False
    destination = OUT / INDEX_NAME
    save(destination, result)
    print(json.dumps(dict(index=str(destination), sha256=sha(destination), qualified_sequences=26, full46_accepted=False)))


if __name__ == '__main__':
    main()
