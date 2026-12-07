"""Finite admission identity checks; successful Linux proof is synthetic."""
import copy
import hashlib
import json
from pathlib import Path

from run_streamed_CPU_entry import require_admission,PREFLIGHT_SHA

HERE=Path(__file__).resolve().parent


def main():
    job=json.loads((HERE/'full-streamed-CPU-job-20261021.json').read_text())['job']
    binding=json.loads((HERE/'local-cache-admission-current-plan.json').read_text())['binding']
    proof=dict(input_runtime_admission_passed=True,
        plan=dict(source_sha256=PREFLIGHT_SHA,cache_archive=job['plan']['cache_archive'],
                  expected_GPU_UUIDs=job['plan']['threaded_optimization']['expected_GPU_UUIDs'],expected_binding=binding),
        input_workers=[dict(rank=r,PID=100+r,input_binding=copy.deepcopy(binding),max_RSS_bytes=100000000) for r in range(4)],
        phases={'source-restore':{'full_byte_readback':True},
                'cache-restore':{'all_archive_and_member_bytes_verified':True,'members':32677},
                'sidecar-restore':{'all_archive_and_member_bytes_verified':True,'members':15}})
    assert require_admission(proof,job)==400000000
    controls={'synthetic_successful_input_admission':True}
    changes={
        'missing_rank':lambda x:x['input_workers'].pop(),
        'duplicate_PID':lambda x:x['input_workers'][1].update(PID=100),
        'wrong_frozen_helper':lambda x:x['plan'].update(source_sha256='0'*64),
        'failed_source_restore':lambda x:x.update(failed_stage='source-restore'),
        'incomplete_input_bytes':lambda x:x['phases']['cache-restore'].update(all_archive_and_member_bytes_verified=False),
        'wrong_model':lambda x:x['input_workers'][0]['input_binding'].update(final_model_sha256='0'*64),
        'missing_cache_member':lambda x:x['phases']['cache-restore'].update(members=32676),
    }
    for label,mutation in changes.items():
        candidate=copy.deepcopy(proof);mutation(candidate)
        try:require_admission(candidate,job)
        except AssertionError:pass
        else:raise AssertionError(label)
        controls[label]=True
    report=dict(passed=True,controls=controls,
        runner_sha256=hashlib.sha256((HERE/'run_streamed_CPU_entry.py').read_bytes()).hexdigest(),
        test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_admission_report_fixture_synthetic=True,real_registered_job_metadata_used=True,
        network_resources_and_full_runner_not_tested=True,
        real_CPU_runtime_or_numerical_checks=0,scientific_acceptance=False)
    (HERE/'full-CPU-entry-admission-controls-20261021.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
