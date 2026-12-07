"""Join the explicit 0010 two-component receipt after the completed index24."""
from pathlib import Path
import argparse
import copy
import hashlib
import importlib.util
import json
import sys

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
P = Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029')
OUT = P / '0010-composite-index-join-on112-20261110'
COLLECTION = ROOT / '0010-composite-collection-container-output/collection-once'
PRIOR = P / '0094-index-join-on112-20261110/original1337-twentyfour-targets-twentyfour-factors-current-source-join-20261110.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def module(name, path, pin):
    assert sha(path) == pin
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser()
    for key in ['prior', 'source7', 'collection', 'external', 'client']:
        parser.add_argument('--' + key + '-SHA256', required=True)
    args = parser.parse_args()
    assert all(len(v) == 64 and all(c in '0123456789abcdef' for c in v) for v in vars(args).values())
    assert sha(P / 'join_collected_teacher1337_receipt.py') == '1c383068fb8e9f4ff9241c58e72f7ade2b9b14d8461f40b9c18de10156429dd3'
    assert sha(P / 'audit_collected_teacher1337_receipt.py') == 'abdf59f097b1e12a351762557938cb86ecfe565cc815340df169c32e39a8079f'
    sys.path.insert(0, str(P))
    import join_collected_teacher1337_receipt as original
    adapter = module('explicit0010_composite_adapter', ROOT / 'audit_0010_composite.py',
                     '574d48aa0ed057552e14dea73a947cb07f53d8284a749cefcaddf532e4f2a8f9')
    adapter_proof = adapter.install(original.audit)
    receiver = module('source7_prerequisite', ROOT / 'verify_original7_once.py',
                      'cbc312577f6245c707e0c0ddeee7b6e08d1b3e7cafb0ed51ee7698b94baf5afc')
    predecessor = receiver.prior24()
    assert sha(PRIOR) == args.prior_SHA256
    assert sha(ROOT / 'index24-output' / PRIOR.name) == args.prior_SHA256
    prior = original.checked_prior(PRIOR, args.prior_SHA256)
    assert prior['full_scoped_qualified_sequences'] == 24
    paths = dict(source7=ROOT / 'source7-0010-once/complete-source-seven.json',
                 collection=COLLECTION / '0010-composite-source-target-factor-readback.json',
                 external=ROOT / '0010-external-preservation-once/saved-external-full-SHA-proof.json',
                 client=ROOT / '0010-source-client-terminal.json')
    for name, path in paths.items():
        assert sha(path) == getattr(args, name + '_SHA256')
    source, proof, external, client = [load(paths[n]) for n in ('source7', 'collection', 'external', 'client')]
    assert source['sequence'] == proof['sequence'] == client['sequence'] == '0010'
    assert source['all7_full_source_SHA_passed_on112'] is True and source['exact_EOF'] is True
    assert proof['source_stream_proof_SHA'] == args.source7_SHA256
    assert proof['source_client_SHA256'] == args.client_SHA256
    assert proof['original7_source_proof'] == source and proof['source_client'] == client
    assert external['external_saved_archive_and_all_members_full_SHA_passed_on112'] is True
    assert external['exact_EOF'] is True and external['phase'] == 'collection'
    terminal = load(ROOT / '0010-composite-collection-terminal.json')
    assert terminal['state']['Status'] == 'exited' and terminal['state']['ExitCode'] == 0
    assert terminal['state']['OOMKilled'] is False
    canonical = copy.deepcopy(proof)
    canonical['target_report'] = str(OUT / 'readback/output/verification/sequence-numeric-result.json')
    canonical['path_mapping_only_original_collection'] = dict(path=str(paths['collection']), sha256=sha(paths['collection']))
    canonical['explicit_original7_full_SHA_EOF_proof'] = dict(path=str(paths['source7']), sha256=sha(paths['source7']))
    restored = copy.deepcopy(canonical)
    restored['target_report'] = proof['target_report']
    del restored['path_mapping_only_original_collection']
    del restored['explicit_original7_full_SHA_EOF_proof']
    assert restored == proof
    save(OUT / 'formal-index-join-once.json', dict(actual_proof_SHA256=vars(args), predecessor=predecessor,
          actual_collection_container=terminal['container_id'], automatic_retry=False))
    receipt = OUT / 'source-bound-path-mapped-composite-receipt.json'
    save(receipt, canonical)
    audit = original.audit.audit(receipt)
    save(OUT / 'composite-collection-metadata-audit.json', audit)
    result = original.joined_index(prior, receipt)
    row = next(r for r in result['rows'] if r['sequence'] == '0010')
    row.update(explicit_original7_full_SHA_EOF_proof=canonical['explicit_original7_full_SHA_EOF_proof'],
               original_collection_receipt=canonical['path_mapping_only_original_collection'],
               collection_protocol=proof['collection_protocol'], original_numeric_exit_code=1,
               factor_repair_exit_code=0, original_failed_attempt_preserved=True,
               verification_source_protocol='source_bound_per_tree_jumps_parse_once_v1')
    result.update(supersedes_current_index=str(PRIOR), supersedes_current_index_SHA=args.prior_SHA256,
                  original_checked_prior_unmodified=True, original_joined_index_unmodified=True,
                  original_audit_unmodified=False, explicit_0010_composite_adapter=adapter_proof,
                  only_new_receipt_target_path_mapped=True)
    assert result['full_scoped_qualified_sequences'] == 25 and result['remaining_target_sequences'] == 21
    assert result['full_scoped_qualified_events'] == prior['full_scoped_qualified_events'] + 124 == 3549
    assert result['full_scoped_qualified_labels'] == prior['full_scoped_qualified_labels'] + 148075 == 2726785
    assert result['factor_qualified_rows'] == prior['factor_qualified_rows'] + 2003 == 91631
    before = {r['sequence']:r for r in prior['rows']}
    for row in result['rows']:
        if row['sequence'] != '0010':
            assert row == before[row['sequence']]
    assert result['full46_accepted'] is False and result['priority_training_admitted'] is False
    assert result['full_A_K_complete'] is False
    destination = OUT / 'original1337-twentyfive-targets-twentyfive-factors-current-source-join-20261110.json'
    save(destination, result)
    print(json.dumps(dict(index=str(destination), sha256=sha(destination), qualified_sequences=25,
                          original_failed_attempt_preserved=True, full46_accepted=False)))


if __name__ == '__main__':
    main()
