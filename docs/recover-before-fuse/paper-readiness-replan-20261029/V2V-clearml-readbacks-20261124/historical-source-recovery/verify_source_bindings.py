import hashlib
import json
import re
from pathlib import Path
ROOT=Path('/Volumes/Data/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/V2V-clearml-readbacks-20261124/historical-source-recovery')
SCRATCH=Path(__file__).resolve().parent
INVENTORY=Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/full81-original-execution-units-20261024/execution-units.json')
INVENTORY_SHA='028f962f47ae98b02a432ddf76e8a3303d7ff53ef3823d03354e36b5301be87d'
JOIN_SHA='c56192857e5cf8c7c8a02d9b40e88628118b160710841a36e75b43a7ac487ebc'
KIND={'raw','factors','structure','causal','fresh_state','conditional_action_search'}
source=INVENTORY.read_bytes();assert hashlib.sha256(source).hexdigest()==INVENTORY_SHA
inventory=json.loads(source)['units']
manifest=json.loads((ROOT/'verified-small-receipts.json').read_text())
archives=json.loads((ROOT/'archive-candidate-map.json').read_text())['archives']
metadata=json.loads((ROOT/'registered-task-artifact-metadata.json').read_text())
tasks={t['id']:t for t in metadata}
receipts=manifest['receipts'];docs={}
for ref in receipts:
 body=(ROOT/ref['local_path']).read_bytes()
 assert len(body)==ref['bytes'] and hashlib.sha256(body).hexdigest()==ref['sha256']
 docs[(ref['task'],ref['key'])]=json.loads(body)
def one(task,suffix):
 ref,=[r for r in receipts if r['task']==task and r['key'].endswith(suffix)]
 return docs[(task,ref['key'])],ref
def case(doc):return [doc[k] for k in ('seed','sequence_id','delay_us')]
verified=[]
for terminal_ref in receipts:
 if not terminal_ref['key'].endswith('six-checks-terminal-full-readback.json'):continue
 task=terminal_ref['task']; terminal=docs[(task,terminal_ref['key'])];n=terminal['unit_index'];original=inventory[n]
 assert task in tasks and tasks[task]['status']=='completed'
 assert terminal[f'complete_unit{n}_six_independent_checks_passed'] is True
 assert terminal['observed_supervisor_exit_code']==0 and terminal['exact_full81_per_case_assertions_passed'] is True
 assert case(terminal)==case(original) and terminal['events']==original['events'] and terminal['factor_rows']==original['expected_original_factor_rows']
 index,index_ref=one(task,'--strict-case-index.json'); joined,join_ref=one(task,'--strict-case-join.json')
 collection,collection_ref=one(task,'--collection-receipt.json');seal,seal_ref=one(task,'--complete-unit-seal.json')
 idx,=index['cases'];row,=joined['cases'];dbsha=terminal['database']['sha256']
 assert case(idx)==case(row)==case(original)
 assert idx['database']['sha256']==row['database_sha256']==seal['files']['sequence-0.sqlite']['sha256']==dbsha
 assert joined['original_join_sha256']==JOIN_SHA and joined['original_per_case_loop_AST_unchanged'] is True
 assert joined['counts']['cases']==1 and joined['counts']['events']==original['events'] and joined['counts']['rows']==original['expected_original_factor_rows']
 assert set(row['reports'])==KIND and terminal['complete_case_for_future_full81_join']==idx
 assert collection['status']=='completed' and collection['all_registered_artifacts_full_SHA'] is True and collection['all_replay_members_full_SHA'] is True
 producer=collection['task'];artifact=collection['artifacts']['complete-unit-archive']
 matches=[a for a in archives[str(n)] if a['task']==producer and a['artifact']['hash']==artifact['sha256'] and a['artifact']['content_size']==artifact['bytes']]
 assert len(matches)==1
 assert collection['artifacts']['complete-unit-seal']['sha256']==seal_ref['sha256']
 assert case(seal)==case(original) and seal['events']==original['events'] and seal['units_sha256']==INVENTORY_SHA
 reports={}
 for kind in sorted(KIND):
  suffix='--'+kind+'.json' if kind in ('raw','factors') else '--'+kind+'--result.json'
  report,ref=one(task,suffix)
  assert ref['sha256']==row['reports'][kind]['sha256']==idx[kind]['sha256']
  term_ref,=[r for r in terminal['complete_SHA_readback'] if r.get('kind')==kind]
  assert term_ref['sha256']==ref['sha256'] and term_ref['bytes']==ref['bytes'] and term_ref['path']==idx[kind]['path']
  if kind in ('raw','factors'):
   assert report['database_sha256']==dbsha and case(report)==case(original)
   assert report['rows']==original['expected_original_factor_rows']
   assert report['collection_receipt_sha256']=='e89fe94e7e40fb211818ecdfdb959420ccfb3bc36e634131213ed9b4ea22fcbc'
   if kind=='raw':
    assert report['events']==original['events'] and report['complete_original_sequence'] is True and report['all_203_features_and_world_state_values_bound_to_raw_cache'] is True
    assert report['atol']==report['rtol']==1e-8
   else:
    assert report['independent_logits_and_factors_recomputed'] is True and report['raw_report_sha256']==idx['raw']['sha256']
    assert report['atol']==report['rtol']==1e-4
  else:
   binding,binding_ref=one(task,'--'+kind+'--binding.json')
   assert binding['kind']==kind and binding['database_sha256']==dbsha and binding['automatic_retry'] is False
   result=report.get('result',report)
   assert result['events']==original['events']
   if kind!='causal':assert result['database_sha256']==dbsha and result['atol']==result['rtol']==1e-8
   required={'structure':['strict_explicit_residual_partition_pass','all_padded_mass_arithmetic_independently_verified'],
             'causal':['all_cumulative_raw_factor_commit_digests_verified','all_admitted_information_and_arrivals_before_decision','no_old_factor_rescore'],
             'fresh_state':['stored_states_and_chosen_outputs_checked'],
             'conditional_action_search':['all_selected_actions_raw_support_legal','bounded_search_gap_and_shared_budget_verified','own_selected_state_export_verified']}
   assert all(result[k] is True for k in required[kind])
  reports[kind]=ref
 verified.append(dict(unit=n,case=case(original),events=original['events'],factor_rows=original['expected_original_factor_rows'],database_sha256=dbsha,
                      producer=producer,archive=matches[0],acceptance_task=task,terminal=terminal_ref,collection=collection_ref,
                      index=index_ref,join=join_ref,seal=seal_ref,reports=reports))
seal_bound=[];ambiguous=[]
for num,candidates in archives.items():
 n=int(num);original=inventory[n]
 if len(candidates)>1:
  ambiguous.append(dict(unit=n,candidates=candidates,reason='Distinct completed archive hashes; no matching registered historical six-check receipt found in bounded project query'))
  continue
 candidate,=candidates;task=candidate['task']
 matching=[r for r in receipts if r['task']==task and r['key'] in (f'unit{n}-seal','complete-unit-seal')]
 if not matching:continue
 ref,=matching;seal=docs[(task,ref['key'])]
 assert case(seal)==case(original) and seal['events']==original['events'] and seal['units_sha256']==INVENTORY_SHA
 assert seal['transport_and_event_coverage_passed'] is True
 seal_bound.append(dict(unit=n,archive=candidate,seal=ref,database=seal['files']['sequence-0.sqlite']))
verified.sort(key=lambda r:r['unit']);seal_bound.sort(key=lambda r:r['unit'])
assert [r['unit'] for r in verified]==[6,7,8,9,10,11,12,13,15,16]
summary=dict(scope='Historical source receipt recovery only; registered small bytes and cross-document bindings verified; archive and database bytes not reread; historical aggregate index bytes remain unavailable; coverage not changed',
             inventory_sha256=INVENTORY_SHA,metadata_tasks_scanned=len(metadata),registered_small_receipts=len(receipts),
             historical_units_with_archive_metadata=len(archives),units_with_verified_six_check_source_bindings=verified,
             units_with_metadata_and_seal_bindings=seal_bound,ambiguous_archive_sources=ambiguous,
             historical_units_without_recovered_six_check_receipts=sorted(set(map(int,archives))-set(r['unit'] for r in verified)),
             historical_units_without_matched_producer_seal=sorted(set(map(int,archives))-set(r['unit'] for r in seal_bound)))
(ROOT/'verified-historical-source-bindings.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(dict(receipts=len(receipts),archive_candidates=len(archives),verified_six_source_bindings=[r['unit'] for r in verified],seal_bound=len(seal_bound),ambiguous=[r['unit'] for r in ambiguous],without_six=len(summary['historical_units_without_recovered_six_check_receipts']),without_seal=summary['historical_units_without_matched_producer_seal'])))
