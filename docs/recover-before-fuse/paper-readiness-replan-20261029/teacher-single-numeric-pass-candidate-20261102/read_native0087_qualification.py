"""New full-driver0087 qualification reader against sealed original label streams.

No numerical calls, model execution, Task mutation, full46 or formal cost claim.
An authorized outer controller must bind this reader, sources and real execution.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import sys

PINS={
 'mixed_single_pass_cohort_reader.py':'841db036be24bf95dcaafb7207e793eebd1e752fa47f1b54c32067a778f514e3',
 'single_pass_report_contract.py':'9f5b5c92a074c471a497f781bc3acfcceff8f0274ea22799d2b55f426ba5d491',
 'single_pass_supervised_process_contract.py':'5784262a3615994dd05efb3f9c46776105d048a5854eeb54f127a5a564fd307a',
 'run_mixed_teacher_single_pass.py':'5adf8183ae88d825f8ddd227c40d6d7d9d87ab46fc300872328811b08d772103',
 'independent_readback.py':'959f95c967666d0c132422b6f12b99f9c1b8b40d13108611ac48df6e06f2f63e'}
BASELINE={
 'baseline-numeric-report.json':'c8417bcf0dfed4911599f9840e68a5a159c271f66f801ebcbce180430e9e0a43',
 'baseline-trajectory-report.json':'b92d285b1c3f3c72c55d03cfd7ecc47a7a2b02096b69f5cc9780c93c306d94f0',
 'candidate-report.json':'6aac033f1e9055a91588b3585a48c99193e88aaa506acb03fa06bd16063322ac'}
REQUEST_SHA='f3630b73d17387f887b26e99e41f7c67797f9b7eac3313876c7a26b778187b8a'
RESULT_SHA='5762ac28a74d07c14071dd1be68994298b32179f2fe215caf0f265deb221fe5e'
MANIFEST_SHA='235690ce3e619606add1c7ebd8a09f8d2e107e321f53e9d0e0829943891d0120'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(name):
    path=Path(__file__).resolve().parent/name;assert sha(path)==PINS[name]
    spec=importlib.util.spec_from_file_location('_qualified_dependency_'+name.replace('.','_'),path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def main():
    ap=argparse.ArgumentParser()
    for name in ('manifest','source-lock','base-entry-root','baseline','attempt','output'):
        ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--source-lock-sha256',required=True)
    a=ap.parse_args();assert sys.platform=='linux' and not sys.flags.optimize
    cohort=load('mixed_single_pass_cohort_reader.py');protocol=load('single_pass_report_contract.py')
    process=load('single_pass_supervised_process_contract.py');driver=load('run_mixed_teacher_single_pass.py')
    original_reader=load('independent_readback.py')
    assert sha(a.manifest)==MANIFEST_SHA and sha(a.source_lock)==a.source_lock_sha256
    closure=driver.source_lock(a.source_lock,a.source_lock_sha256,a.base_entry_root)
    base=driver.load_base(a.base_entry_root);data=base.read_manifest(a.manifest,MANIFEST_SHA)
    row=next(r for r in data['rows'] if r['sequence_id']=='0087')
    read=original_reader.strict
    for name,pin in BASELINE.items():assert sha(a.baseline/name)==pin
    originals={name:read((a.baseline/name).read_bytes()) for name in BASELINE}
    target_root=a.attempt/'sequence-output';report_path=target_root/'single-pass-independent-targets.json'
    report_pin=sha(report_path);report=read(report_path.read_bytes())
    evidence={}
    for key,name in [('candidate_report','candidate-report.json'),('requests','candidate-requests.bin'),('results','candidate-results.bin')]:
        path=target_root/'single-pass-evidence'/name
        evidence[key]=dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path))
    record=dict(sequence_id='0087',protocol='single_numeric_pass_v1',evidence=evidence)
    checked=cohort.validate_new(report,record,row,data,MANIFEST_SHA,closure,a.source_lock_sha256,target_root,protocol)
    expected=dict(sequence_id='0087',driver_SHA256=process.DRIVER_SHA,supervisor_SHA256=process.SUPERVISOR_SHA,
        python_executable=sys.executable,child_output_directory=str(target_root),
        independent_observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    process_fields=process.validate(read((a.attempt/'child-start.json').read_bytes()),
        read((a.attempt/'process.json').read_bytes()),expected)
    execution=read((target_root/'execution.json').read_bytes())
    assert execution['sequence']=='0087' and execution['failure'] is None and execution['automatic_retry'] is False
    candidate=report['single_pass_targets']['protocol_report']
    original_reader.validate_results(originals['baseline-numeric-report.json']['result'],
        originals['baseline-trajectory-report.json']['result'],candidate['result'])
    for suffix,pin,key in [('requests',REQUEST_SHA,'requests'),('results',RESULT_SHA,'results')]:
        current=Path(evidence[key]['path']).read_bytes();assert len(current)==553824 and hashlib.sha256(current).hexdigest()==pin
        for phase in ('baseline-numeric','baseline-trajectory','candidate'):
            old=a.baseline/(phase+'-'+suffix+'.bin')
            assert old.stat().st_size==553824 and sha(old)==pin and old.read_bytes()==current
    assert candidate['label_result_aggregate_sha256']==originals['candidate-report.json']['label_result_aggregate_sha256']
    assert sha(report_path)==report_pin and sha(a.manifest)==MANIFEST_SHA
    assert driver.source_lock(a.source_lock,a.source_lock_sha256,a.base_entry_root)==closure
    for name,pin in BASELINE.items():assert sha(a.baseline/name)==pin
    for name,pin in PINS.items():assert sha(Path(__file__).resolve().parent/name)==pin
    result=dict(kind='single_pass_actual_native0087_driver_against_sealed_baseline_fields_v1',
        events=20,labels=17307,checked_source_native_factor_report=checked,
        process_observation=process_fields,target_report_SHA256=report_pin,
        complete_ordered_original_input_and_result_bytes_equal=True,
        original_complete_trajectory_result_equal_except_elapsed=True,
        semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],
        real_launch_identity_and_saved_output_transport_still_required=True,
        formal_same_resource_cost_comparison=False,live_task_switch_authorized=False,
        full46_teacher_accepted=False,priority_training_admitted=False,full_A_K_complete=False)
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(dict(events=20,labels=17307,report=str(a.output),full46_teacher_accepted=False)))

if __name__=='__main__':main()
