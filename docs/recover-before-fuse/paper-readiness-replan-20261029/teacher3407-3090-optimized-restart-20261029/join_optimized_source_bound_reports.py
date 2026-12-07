"""Read unchanged original0087 plus45 optimized reports under their true sources.

This local join requires terminal collection evidence supplied by the separate
ClearML collector. It does not publish, collect remotely, run numerics, or grant
the additional five-scope/full-teacher/priority-training admission gates.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import re
import subprocess
import sys

import check_source_family_reports as family

HERE=Path(__file__).resolve().parent
BASE=Path('/Volumes/Data/test/recover-before-fuse')
MANIFEST='235690ce3e619606add1c7ebd8a09f8d2e107e321f53e9d0e0829943891d0120'
BASE_PACKAGE='b39feb297d004c178077d46e67f3d3622f9b418c4969c345de71f9caf24a28be'
PILOT_REPORT='e9da0d0696c9034ab5cbb06883f5e19c7ce3d8821a1e89c54e9a3aa17a514de3'
PILOT_RECEIPT='be04f5b63d1cb8afdb8a89be5de33ac500c6be0436cba8d007e61a8b702b8873'
NEW_PROTOCOL='3090_jumps_once'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ordinary(p):return family.ordinary(p)
def read(p,expected):
    p=ordinary(p);assert sha(p)==expected
    return json.loads(p.read_bytes())
def save(p,x):
    with ordinary(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def validate_binding(binding):
    assert binding['kind']=='teacher3407_3090_jumps_once_execution_binding_v1'
    assert binding['manifest_sha256']==MANIFEST and binding['input_package_sha256']==BASE_PACKAGE
    assert binding['parallel_sequences']==8 and binding['CUDA_disabled'] is True
    for key in ('task_source_sha256','source_overlay_sha256','submission_sha256'):
        assert re.fullmatch('[0-9a-f]{64}',binding[key])
    assert re.fullmatch('[0-9a-f]{32}',binding['task_id'])
    submission=read(binding['submission_path'],binding['submission_sha256'])
    assert submission['task_id']==binding['task_id']
    assert submission['source_sha256']==binding['task_source_sha256']
    assert submission['overlay_sha256']==binding['source_overlay_sha256']
    assert submission['manifest_sha256']==MANIFEST
    return submission

def validate_optimized_receipt(proof,binding,expected):
    assert proof['kind']=='teacher3407_3090_jumps_once_remaining45_terminal_collection_v1'
    assert proof['task_id']==binding['task_id'] and proof['task_status_snapshot']=='completed'
    assert proof['manifest_sha256']==MANIFEST
    for key in ('task_source_sha256','source_overlay_sha256','submission_path','submission_sha256'):
        assert proof[key]==binding[key]
    assert proof['all_downloaded_SHA_read_back'] is True
    assert sorted(proof['available_registered_sequences'])==expected
    assert proof['orchestration']['errors']==[] and proof['orchestration']['completed_report_count']==45
    contract=proof['source_execution_contract']
    assert contract['task_id']==binding['task_id'] and contract['input_manifest_sha256']==MANIFEST
    assert contract['candidate_overlay_SHA']==binding['source_overlay_sha256']
    assert contract['expected_sequences']==expected and contract['new_report_count']==45
    assert contract['reused_sequence']=='0087' and contract['reused_report_SHA']==PILOT_REPORT
    assert contract['report_headers_rewritten'] is False
    assert contract['source_aware_full46_join_still_required'] is True and contract['full46_accepted'] is False
    return proof

def transport_report(record,binding,expected):
    report=ordinary(record['path']);receipt_path=ordinary(record['collection_receipt_path'])
    r=read(report,record['sha256']);proof=read(receipt_path,record['collection_receipt_sha256'])
    sid=record['sequence_id'];assert r['sequence_id']==sid
    if record['protocol']=='restored112_payload_cache':
        assert sid=='0087' and record['sha256']==PILOT_REPORT
        assert record['collection_receipt_sha256']==PILOT_RECEIPT
        assert proof['sequence']==sid and proof['all_output_bytes_SHA_read_back'] is True and proof['container_exit_code']==0
        assert proof['source_proof']['manifest_sha256']==family.FAMILIES['restored112_payload_cache']['manifest_sha256']
        assert proof['all_original_per_report_checks']['checked_sequences']==[sid]
        transport=json.loads((receipt_path.parent/'all-output-SHA-readback.json').read_bytes())
        assert transport['all_remote_local_SHA_equal'] is True
        item=transport['files']['output/independent-targets.json']
        assert item['sha256']==record['sha256'] and report==receipt_path.parent/'readback/output/independent-targets.json'
    else:
        assert record['protocol']==NEW_PROTOCOL and sid in expected
        validate_optimized_receipt(proof,binding,expected)
        files=proof['downloaded_artifacts'];item=files['independent-targets-'+sid]
        assert ordinary(item['path'])==report and item['sha256']==record['sha256']
        assert report.stat().st_size==item['bytes']
        execution=files['execution-'+sid];e=read(execution['path'],execution['sha256'])
        assert ordinary(execution['path']).stat().st_size==execution['bytes']
        assert e['sequence']==sid and e['failure'] is None
    return r

def source_checks(groups,out):
    proofs={}
    for protocol,records in groups.items():
        index=out/(protocol+'-records.json');save(index,records)
        dest=out/(protocol+'-source-check.json')
        subprocess.run([sys.executable,'-B',str(HERE/'check_source_family_reports.py'),'--protocol',protocol,
            '--records',str(index),'--records-sha256',sha(index),'--output',str(dest)],check=True)
        proofs[protocol]=json.loads(dest.read_bytes())
        assert proofs[protocol]['all_original_per_report_assertions_preserved']==30
    return proofs

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--preflight-only',action='store_true')
    ap.add_argument('--index',type=Path);ap.add_argument('--index-sha256')
    ap.add_argument('--execution-binding',type=Path);ap.add_argument('--execution-binding-sha256')
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not sys.flags.optimize
    out=ordinary(a.output);assert out.is_relative_to(BASE);out.mkdir(exist_ok=False)
    data=read(HERE/'entry/candidate-input-manifest.json',MANIFEST)
    old=read(family.FAMILIES['restored112_payload_cache']['source']/'candidate-input-manifest.json',family.FAMILIES['restored112_payload_cache']['manifest_sha256'])
    strip=lambda d:{k:v for k,v in d.items() if k not in ('verification_source_chain','driver_pins')}
    assert canonical(strip(data))==canonical(strip(old))
    assert {k:v for k,v in data['driver_pins'].items() if k!='run_mixed_teacher_numeric.py'}=={k:v for k,v in old['driver_pins'].items() if k!='run_mixed_teacher_numeric.py'}
    ids=sorted(r['sequence_id'] for r in data['rows']);assert len(ids)==len(set(ids))==46
    expected=[sid for sid in ids if sid!='0087'];assert len(expected)==45
    protocols=('restored112_payload_cache',NEW_PROTOCOL)
    if a.preflight_only:
        source_checks({name:[] for name in protocols},out)
        save(out/'source-preflight.json',dict(all_source_checks_passed=True,source_families=list(protocols),
             original_30_per_report_assertions_retained=True,production_inputs_models_budgets_identical=True,
             reports_validated=0,numeric_executed=False,full46_accepted=False));return
    assert a.index and a.index_sha256 and a.execution_binding and a.execution_binding_sha256
    binding=read(a.execution_binding,a.execution_binding_sha256);validate_binding(binding)
    records=read(a.index,a.index_sha256)['reports']
    assert len(records)==46 and sorted(r['sequence_id'] for r in records)==ids
    assert len({str(ordinary(r['path'])) for r in records})==46
    groups={protocol:[r for r in records if r['protocol']==protocol] for protocol in protocols}
    assert len(groups['restored112_payload_cache'])==1 and groups['restored112_payload_cache'][0]['sequence_id']=='0087'
    assert sorted(r['sequence_id'] for r in groups[NEW_PROTOCOL])==expected
    reports=[transport_report(r,binding,expected) for r in records]
    proofs=source_checks(groups,out)
    assert sum(r['events'] for r in reports)==7445
    assert sum(r['original_factors']['rows'] for r in reports)==223355
    assert sum(r['numeric']['labels'] for r in reports)==5560061
    assert all(r['original_factors']['reference_binding']==reports[0]['original_factors']['reference_binding'] for r in reports)
    counts={data['old_source_task']:0,data['collection_task']:0}
    for r in reports:counts[r['source_task']]+=1
    assert counts=={data['old_source_task']:11,data['collection_task']:35}
    assert sum(v['subset']['labels'] for v in proofs.values())==5560061
    assert sha(a.index)==a.index_sha256 and sha(a.execution_binding)==a.execution_binding_sha256
    for record in records:transport_report(record,binding,expected)
    result=dict(kind='teacher3407_original0087_and_optimized45_source_bound_join_v1',at=datetime.datetime.now().astimezone().isoformat(),
        sequences=46,events=7445,factor_rows=223355,targets=5560061,production_source_counts=counts,
        actual_verifier_source_counts={name:len(rows) for name,rows in groups.items()},
        all46_complete_reports_numerically_joined=True,all_original_per_report_gates_preserved=True,
        report_headers_rewritten=False,semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],
        index_sha256=a.index_sha256,execution_binding_sha256=a.execution_binding_sha256,
        source_check_files={name:{'path':str(out/(name+'-source-check.json')),'sha256':sha(out/(name+'-source-check.json'))} for name in protocols},
        remaining_five_scopes_join_required=True,formal_resource_comparison=False,
        full_teacher_scientific_acceptance=False,priority_training_admitted=False,full_A_K_complete=False)
    save(out/'complete46-source-bound-numeric-join.json',result)
    print(json.dumps({k:result[k] for k in ('sequences','events','factor_rows','targets','full_teacher_scientific_acceptance')}))

if __name__=='__main__':main()
