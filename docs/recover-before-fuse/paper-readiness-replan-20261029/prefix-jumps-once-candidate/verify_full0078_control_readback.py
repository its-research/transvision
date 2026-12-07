"""Independently join one completed candidate control to the sealed original."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
BASE=Path('/Volumes/Data/test/recover-before-fuse')
OLD=ROOT/'docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/independent-reader-payload-cache-candidate-20261028/independent-snapshot-tree-cache-source-bound-v2-20261028/full0078-trajectory-comparison-20261028T1802'
EXPECTED_BASELINE='b14f2669f40e615873706df37868a01297d232e61fad3bb65b938f820a35ab72'
EXPECTED_LABELS='f17cf38febe7333b4a4601612b967a9c6a80f5dfc75f4b502623dc6dcda3fd58'
EXPECTED_DB='2c86c4d71c0ac8f57524fc4b5bd10f9dfc74be5032aa7787ed2e6512a7ea09d2'


def digest(path):
    path=Path(path);h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(4*1024**2),b''):h.update(data)
    return dict(path=str(path.resolve()),bytes=path.stat().st_size,sha256=h.hexdigest())


def verify(folder,terminal_observation):
    folder=Path(folder).resolve();terminal_observation=Path(terminal_observation).resolve()
    process=json.loads(terminal_observation.read_bytes())
    launch=json.loads((HERE/'actual-full0078-control-launch.json').read_bytes())
    assert process['session_id']==launch['session_id'] and process['exit_code']==0
    assert str(folder)==launch['output_directory']
    assert digest(HERE/'verify_full0078_control_readback.py')==launch['collector']
    assert digest(HERE/'first-full0078-control-contract.json')==launch['contract']
    assert process['source']=='actual_unified_exec_terminal_result'
    assert not (folder/'failure.json').exists()
    end=json.loads((folder/'exit.json').read_bytes())
    result=json.loads((folder/'candidate-result.json').read_bytes())
    preflight=json.loads((folder/'preflight.json').read_bytes())
    attempt=json.loads((folder/'attempt.json').read_bytes())
    contract=json.loads((HERE/'first-full0078-control-contract.json').read_bytes())
    for expected in contract['sources']:assert digest(expected['path'])==expected
    assert end['exit_code']==0 and end['result_sha256']==digest(folder/'candidate-result.json')['sha256']
    assert attempt['entry_sha256']==digest(HERE/'check_full0078_once.py')['sha256']
    assert preflight['candidate_SHA']==digest(HERE/'jumps_once.py')['sha256']
    assert preflight['semantic_atol']==preflight['semantic_rtol']==1e-8
    assert preflight['original_input_SHA']==EXPECTED_DB
    for path,expected in preflight['pins'].items():assert digest(path)['sha256']==expected
    assert digest(OLD/'baseline-result.json')['sha256']==EXPECTED_BASELINE
    baseline=json.loads((OLD/'baseline-result.json').read_bytes())
    a=(OLD/'baseline-per-label-digests.bin').read_bytes()
    b=(folder/'candidate-per-label-digests.bin').read_bytes()
    assert len(a)==len(b)==843264 and a==b and hashlib.sha256(b).hexdigest()==EXPECTED_LABELS
    assert result['events']==result['frozen_result']['events']==40
    assert result['labels']==result['frozen_result']['labels']==26352
    assert result['frozen_result']['atol']==result['frozen_result']['rtol']==1e-8
    assert {k:v for k,v in result['frozen_result'].items() if k!='elapsed_seconds'}=={k:v for k,v in baseline['frozen_result'].items() if k!='elapsed_seconds'}
    assert result['per_label_digest_sha256']==EXPECTED_LABELS
    assert result['per_label_digest_bytes']==843264
    stats=result['structural_parse_stats']
    assert stats['verification_calls']==stats['full_tree_verifications_completed']
    assert stats['transformation']['reverse_transform_full_AST_equals_original']
    assert stats['transformation']['original_assert_count']==stats['transformation']['candidate_assert_count']
    assert stats['numeric_results_cached'] is stats['tree_validation_cached'] is False
    for key in ['all_original_per_label_return_bytes_equal','whole_frozen_summary_equal_except_elapsed','input_SHA_unchanged','timing_comparison_not_contemporaneous_or_isolated']:assert result[key] is True
    for key in ['full0010_repair_proven','full_six_oracle_acceptance','production_or_remote_tasks_modified']:assert result[key] is False
    db=BASE/'teacher1337-original0078-source-bound-lossless-storage-20261028T0752/sequence0078.compact.sqlite'
    assert digest(db)['sha256']==EXPECTED_DB
    files=[digest(p) for p in folder.rglob('*') if p.is_file()]
    report=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='independent_complete0078_jumps_once_control_readback',
                scope='one complete original trajectory oracle only; no added qualified teacher sequence',
                actual_terminal_observation=digest(terminal_observation),all_files_complete_SHA=files,
                execution_contract=digest(HERE/'first-full0078-control-contract.json'),
                sealed_original_baseline=digest(OLD/'baseline-result.json'),
                frozen_input_SHA=EXPECTED_DB,events=40,labels=26352,per_label_digest_SHA=EXPECTED_LABELS,
                entire_label_bytes_compared=843264,all_label_results_and_full_summary_exact=True,
                candidate_wall_seconds=result['wall_seconds'],candidate_CPU_seconds=result['CPU_seconds'],
                historical_baseline_wall_seconds=baseline['wall_seconds'],
                observed_candidate_to_historical_baseline_ratio=result['wall_seconds']/baseline['wall_seconds'],
                elapsed_evidence_is_not_contemporaneous_or_isolated=True,
                structural_parse_stats=result['structural_parse_stats'],semantic_atol=1e-8,semantic_rtol=1e-8,
                new_qualified_sequences=0,full0010_repair_proven=False,full_six_oracle_acceptance=False,
                remaining_required='112 original environment control and full0010 once-authorized execution under original4h bound',
                no_source_data_deleted=True,no_production_tasks_modified=True)
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--terminal-observation',type=Path,required=True)
    args=p.parse_args();target=args.folder/'independent-readback.json';assert not target.exists()
    result=verify(args.folder,args.terminal_observation)
    with target.open('x') as f:json.dump(result,f,indent=2,ensure_ascii=False);f.write('\n')
    print(json.dumps(dict(report=str(target),sha256=digest(target)['sha256'],wall_seconds=result['candidate_wall_seconds'],
                         labels=result['labels'],all_exact=True,full0010_repair_proven=False)))


if __name__=='__main__':main()
