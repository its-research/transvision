"""Prepare, never dispatch, one source-bound parser candidate for original0010."""
from pathlib import Path
import ast
import copy
import datetime
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ORIGINAL = ROOT/'docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/sequence0010-current-raw-retry-input-preparation/complete-candidate'
HELPER = ROOT/'docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/independent-reader-payload-cache-candidate-20261028/independent-snapshot-tree-cache-source-bound-v2-20261028'
CONTROL = Path('/Volumes/Data/test/recover-before-fuse/teacher1337-prefix-jumps-once-full0078-20261029T1228/independent-readback.json')
OUT = HERE/'sequence0010-preparation'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ref(path):
    path=Path(path); return dict(path=str(path.resolve()), bytes=path.stat().st_size, sha256=sha(path))
def change(text, before, after, count=1):
    assert text.count(before)==count, (before, text.count(before))
    return text.replace(before, after)
def save(name, value):
    with (OUT/name).open('x') as f: json.dump(value, f, indent=2); f.write('\n')
def source(name, text):
    ast.parse(text)
    with (OUT/name).open('x') as f: f.write(text)


LOAD = '''
def load_structural_candidate(contract, numeric):
    """Only load the exact controlled candidate, retaining independent arithmetic."""
    proof_spec = contract['optimization']['complete0078_control']
    proof = pinned_json(Path('/job') / proof_spec['name'], proof_spec['sha256'])
    assert proof['events'] == 40 and proof['labels'] == 26352
    assert proof['all_label_results_and_full_summary_exact']
    assert proof['semantic_atol'] == proof['semantic_rtol'] == 1e-8
    assert proof['new_qualified_sequences'] == 0
    for name, pin in contract['optimization_sources'].items():
        target = ordinary(Path('/runtime') / name)
        assert target.stat().st_size == pin['bytes'] and sha(target) == pin['sha256']
    def load(name, filename):
        spec = importlib.util.spec_from_file_location(name, Path('/runtime') / filename)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        return module
    candidate = load('source_bound_jumps_once_candidate', 'jumps_once.py')
    binding = load('original_numeric_source_binding_only', 'original_source_binding.py')
    binding.verify_frozen_numeric(numeric)
    return candidate, binding

'''


def main():
    assert not OUT.exists()
    assert sha(ORIGINAL/'run_sequence0010_payload_cache_retry.py') == '02e401daf5fd5aa01432efe13e0563cb1d6d2cf3d68aae1524f172885b70aef9'
    assert sha(ORIGINAL/'sequence0010-payload-cache-retry-contract.json') == '82894d642f9e10a935488b298c99478075789262b1fb93236873f54e35ba90de'
    proof = json.loads(CONTROL.read_bytes())
    assert proof['all_label_results_and_full_summary_exact'] and proof['events']==40 and proof['labels']==26352
    assert proof['semantic_atol']==proof['semantic_rtol']==1e-8
    assert proof['structural_parse_stats']['transformation']['reverse_transform_full_AST_equals_original']
    assert sha(HERE/'jumps_once.py')=='ea4c0b597f5ce49b36c9d331f12338f8049236acdb6f621f0e85f85fd41a8956'
    assert sha(HELPER/'snapshot_cache.py')=='ac4eada813a4c53484531db8321af9abfcfa72ac688a7b6d3628be5e4f49e84e'
    OUT.mkdir()
    runner=(ORIGINAL/'run_sequence0010_payload_cache_retry.py').read_text()
    runner=change(runner, '\ndef execute(contract_path, expected_sha, output):', LOAD+'\ndef execute(contract_path, expected_sha, output):')
    runner=change(runner, 'real_teacher_sequence0010_payload_cache_retry_numeric_contract_v1', 'real_teacher_sequence0010_jumps_once_retry_numeric_contract_v1')
    runner=change(runner, "        driver, refs = acceptor.modules()", "        driver, refs = acceptor.modules()\n        optimizer, source_binding = load_structural_candidate(contract, refs['trajectory'].numeric)")
    old_block="""            with bind_compact_sqlite(database, sealed['decoded_sha256'], pins) as transport:
                result = driver.verify_sequence(database, sealed['decoded_sha256'], refs, admission, progress)
                assert transport.open_count >= 6"""
    new_block="""            with optimizer.installed(refs['trajectory'].numeric, source_binding) as parsed:
                with bind_compact_sqlite(database, sealed['decoded_sha256'], pins) as transport:
                    result = driver.verify_sequence(database, sealed['decoded_sha256'], refs, admission, progress)
                    assert transport.open_count >= 6
            source_binding.verify_frozen_numeric(refs['trajectory'].numeric)
            parsed_stats = parsed.stats()
            assert parsed_stats['verification_calls'] == parsed_stats['full_tree_verifications_completed']
            assert parsed_stats['verification_calls'] > 0
            assert parsed_stats['transformation']['reverse_transform_full_AST_equals_original']
            import resource
            write('structural-parse-optimization.json', dict(source_SHA=contract['optimization_sources'],
                  complete0078_control=contract['optimization']['complete0078_control'], stats=parsed_stats,
                  semantic_ATOL_RTOL=[1e-8,1e-8], original_numeric_arithmetic_unchanged=True,
                  no_target_or_tree_validation_results_cached=True,
                  process_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  full_attempt_CPU_seconds=time.process_time()))"""
    runner=change(runner,old_block,new_block)
    runner=change(runner,'unchanged_six_oracles_complete=True','original_six_checks_complete_with_source_bound_parser=True')
    runner=change(runner,"        assert sha(contract_path) == expected_sha", "        for name, spec in contract['optimization_sources'].items():\n            assert sha(ordinary(Path('/runtime') / name)) == spec['sha256']\n        assert sha(contract_path) == expected_sha")
    source('run_sequence0010_payload_cache_retry.py',runner)
    pre=(ORIGINAL/'preflight_retry0010.py').read_text()
    pre=change(pre,"driver,refs=a.modules()", """driver,refs=a.modules()
candidate,binding=m.load_structural_candidate(contract,refs['trajectory'].numeric)
control_path=Path('/runtime')/'validate_runtime_synthetic.py'
spec=importlib.util.spec_from_file_location('same_runtime_synthetic_jumps_control',control_path)
control=importlib.util.module_from_spec(spec);spec.loader.exec_module(control)
synthetic=control.validate(refs['trajectory'].numeric,candidate,binding,Path('/runtime')/'synthetic_tree_fixture.py',contract['optimization_sources']['synthetic_tree_fixture.py']['sha256'])
assert synthetic['synthetic_candidate_checks_passed']""")
    pre=change(pre,"'numeric_oracle_called':False", "'real_sequence_numeric_oracle_called':False,'candidate_synthetic_control':synthetic")
    source('preflight_retry0010.py',pre)
    controller=(ORIGINAL/'control_retry0010_once.py').read_text()
    controller=controller.replace('rbf-original1337-retry0010-cache-numeric-20261028','rbf-original1337-retry0010-jumps-once-20261029')
    controller=controller.replace('original1337_retry0010_full_independent_numeric_once','original1337_retry0010_jumps_once_full_numeric_once')
    controller=controller.replace('original1337_retry0010_stage_and_source_preflight_once','original1337_retry0010_jumps_once_stage_preflight_once')
    controller=change(controller,"assert observed['numeric_oracle_called'] is False", "assert observed['real_sequence_numeric_oracle_called'] is False\n assert observed['candidate_synthetic_control']['synthetic_candidate_checks_passed']")
    source('control_retry0010_once.py',controller)
    collector=(ORIGINAL/'collect_retry0010_once.py').read_text()
    collector=change(collector,"POSTCHECK=HERE.parents[1]/'postcheck_original_rank6_completed.py'", 'POSTCHECK=Path('+repr(str(ORIGINAL.parents[1]/'postcheck_original_rank6_completed.py'))+')')
    collector=collector.replace('rbf-original1337-retry0010-cache-numeric-20261028','rbf-original1337-retry0010-jumps-once-20261029')
    collector=collector.replace("report['unchanged_six_oracles_complete']", "report['original_six_checks_complete_with_source_bound_parser']")
    collector=change(collector," n=report['numeric'];", """ optimization=json.loads((v/'structural-parse-optimization.json').read_bytes())
 assert optimization['source_SHA']==c['optimization_sources']
 assert optimization['complete0078_control']==c['optimization']['complete0078_control']
 assert optimization['semantic_ATOL_RTOL']==[1e-8,1e-8] and optimization['original_numeric_arithmetic_unchanged']
 assert optimization['no_target_or_tree_validation_results_cached']
 stats=optimization['stats'];assert stats['verification_calls']==stats['full_tree_verifications_completed']>0
 assert stats['transformation']['reverse_transform_full_AST_equals_original']
 assert stats['transformation']['original_assert_count']==stats['transformation']['candidate_assert_count']
 assert stats['numeric_results_cached'] is stats['tree_validation_cached'] is False
 n=report['numeric'];""")
    collector=change(collector,"original_six_numeric_oracles_passed=True,", "original_six_numeric_oracles_passed=True,source_bound_structural_parser_optimization=optimization,")
    source('collect_retry0010_once.py',collector)
    manifest=json.loads((ORIGINAL/'source-stage-manifest.json').read_bytes())
    contract=json.loads((ORIGINAL/'sequence0010-payload-cache-retry-contract.json').read_bytes())
    contract['kind']='real_teacher_sequence0010_jumps_once_retry_numeric_contract_v1'
    contract['runner']={'name':'run_sequence0010_payload_cache_retry.py',**{k:v for k,v in ref(OUT/'run_sequence0010_payload_cache_retry.py').items() if k!='path'}}
    additions={'jumps_once.py':HERE/'jumps_once.py','original_source_binding.py':HELPER/'snapshot_cache.py',
               'validate_runtime_synthetic.py':HERE/'validate_runtime_synthetic.py','synthetic_tree_fixture.py':HELPER/'test_large_synthetic_snapshot.py'}
    contract['optimization_sources']={name:dict(name=name,bytes=p.stat().st_size,sha256=sha(p)) for name,p in additions.items()}
    contract['optimization']=dict(complete0078_control=dict(name='0078-independent-readback.json',bytes=CONTROL.stat().st_size,sha256=sha(CONTROL)),
      transformation='only three repeated JSON parses in frozen RootTree._verify replaced by one per-tree decoded map; inverse AST preserves all remaining code',
      no_numeric_or_tree_validation_results_cached=True,full0010_repair_not_yet_proven=True,
      Linux_same_runtime_synthetic_gate_required=True,separate_failed_retry_authorization_required=True)
    contract['scope']='Preparation only: original0010 124events,2003factors, six independent checks with a controlled source-bound structural parser; original1e-8/1e-4 and14400seconds preserved; no CPU/RAM/thread/affinity caps added. New once-only retry grant required.'
    contract['verification_source_chain']['all_original_numerical_oracles_unchanged']=False
    contract['verification_source_chain']['original_numeric_arithmetic_and_tolerances_unchanged']=True
    contract['verification_source_chain']['scoped_source_bound_structural_parser_replacement']=True
    save('sequence0010-payload-cache-retry-contract.json',contract)
    for entry in manifest['files']:
        if entry['name'] in ['run_sequence0010_payload_cache_retry.py','preflight_retry0010.py','sequence0010-payload-cache-retry-contract.json']:
            path=OUT/entry['name'];entry.update(source=str(path),bytes=path.stat().st_size,sha256=sha(path))
        else:
            path=Path(entry['source']);assert path.stat().st_size==entry['bytes'] and sha(path)==entry['sha256']
    for name,path in additions.items():manifest['files'].append(dict(name='runtime/'+name,source=str(path),bytes=path.stat().st_size,sha256=sha(path)))
    manifest['files'].append(dict(name='0078-independent-readback.json',source=str(CONTROL),bytes=CONTROL.stat().st_size,sha256=sha(CONTROL)))
    manifest.update(file_count=len(manifest['files']),total_bytes=sum(v['bytes'] for v in manifest['files']),numeric_execution=False,
      prior_failed_attempt_preserved=True,no_new_original_data_copies=True)
    save('source-stage-manifest.json',manifest)
    original_functions={n.name:ast.dump(n,include_attributes=False) for n in ast.parse((ORIGINAL/'run_sequence0010_payload_cache_retry.py').read_text()).body if isinstance(n,ast.FunctionDef)}
    candidate_functions={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(runner).body if isinstance(n,ast.FunctionDef)}
    unchanged=[name for name in original_functions if name!='execute']
    for name in unchanged:assert original_functions[name]==candidate_functions[name]
    assert contract['resources']==json.loads((ORIGINAL/'sequence0010-payload-cache-retry-contract.json').read_bytes())['resources']
    save('prepared-local-only.json',dict(at=datetime.datetime.now().astimezone().isoformat(),manifest=ref(OUT/'source-stage-manifest.json'),
      contract=ref(OUT/'sequence0010-payload-cache-retry-contract.json'),collector=ref(OUT/'collect_retry0010_once.py'),controller=ref(OUT/'control_retry0010_once.py'),
      full0078_control=ref(CONTROL),unchanged_original_helper_functions=unchanged,original_resource_contract_exact=True,
      source_stage_executed=False,Linux_preflight_executed=False,numeric_execution_started=False,source_upload_authorization_pending=True,
      new_once_only_retry_grant_pending=True,new_original_data_bytes=0,new_small_file_bytes=manifest['total_bytes']))
    print(json.dumps(dict(preparation=str(OUT),manifest=ref(OUT/'source-stage-manifest.json'),files=manifest['file_count'],bytes=manifest['total_bytes'],executed=False)))


if __name__=='__main__': main()
