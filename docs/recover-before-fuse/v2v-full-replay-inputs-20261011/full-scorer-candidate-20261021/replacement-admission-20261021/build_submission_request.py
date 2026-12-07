"""Build a reviewable request only; no ClearML mutation or upload capability."""
import datetime
import hashlib
import json
from pathlib import Path

from check_predecessor_and_workers import assess, PREDECESSOR, WORKER

HERE = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def build(prepared, plan, predecessor, receipt, workers, attempts,
          admission, authority, now):
    """All inputs are evidence snapshots; this result never authorizes enqueue."""
    status = assess(predecessor, receipt, workers, attempts, now)
    require(status['predecessor_and_worker_prerequisites_passed'],
            '; '.join(status['reasons']))
    pin = prepared['recipe']['qualification_plan']['sha256']
    require(plan['complete_events'] == 5979 and plan['world_size'] == 4
            and len(plan['sequences']) == 9
            and plan['branch_state_execution_authorized'] is False,
            'wrong full scorer scope')
    require(prepared['predecessor_task'] == PREDECESSOR
            and prepared['expected_worker'] == WORKER, 'wrong prepared route')
    require(authority.get('scope') == prepared['scope']
            and authority.get('qualification_plan_sha256') == pin
            and authority.get('execution_authorized') is True
            and authority.get('automatic_retry') is False,
            'applicable execution authority missing')
    require(admission.get('worker') == WORKER
            and admission.get('qualification_plan_sha256') == pin,
            'resource evidence does not bind this workload')
    age = (now - datetime.datetime.fromisoformat(admission['checked_at'])).total_seconds()
    require(0 <= age < 90, 'resource evidence stale or future')
    require(len(admission.get('GPU_UUIDs', [])) == 4
            and set(admission['GPU_UUIDs']) == set(plan['expected_GPU_UUIDs']),
            'physical UUID mismatch')
    require(admission.get('compute_processes') == [], 'physical cards occupied')
    for check in ('CPU_RAM_contract_passed', 'disk_coexistence_contract_passed',
                  'runtime_contract_passed', 'GPU_memory_contract_passed',
                  'shared_teacher_reserve_accounted'):
        require(admission.get(check) is True, 'unqualified resource: ' + check)
    require(bool(admission.get('evidence_files')), 'missing resource evidence files')
    for item in admission['evidence_files']:
        p = Path(item['path'])
        require(p.stat().st_size == item['bytes'] and digest(p) == item['sha256'],
                'resource evidence byte mismatch')
    return dict(scope=prepared['scope'], qualification_plan_sha256=pin,
                expected_worker=WORKER, predecessor_task=PREDECESSOR,
                recipe=prepared['recipe'], upload_files=prepared['upload_files'],
                input_assets=prepared['input_assets'], bootstrap_path=prepared['bootstrap_path'],
                authority=authority, resource_admission=admission,
                reviewed_snapshot_at=now.isoformat(), automatic_retry=False,
                request_prepared=True, task_created=False, ready_to_enqueue=False,
                remaining=['Re-read exact predecessor and complete terminal receipts',
                           'Re-read physical worker intersection and existing attempts immediately before mutation',
                           'Byte-verify inputs, bootstrap, environment and each uploaded artifact',
                           'Persist exclusive attempt marker before task creation; never repeat uncertain creation'],
                scientific_acceptance=False)


def verify_lineage():
    lineage_path = HERE.parent / 'replacement-predecessor-lineage-20261021.json'
    lineage = json.loads(lineage_path.read_text())
    require(lineage['qualified_replacement'] == PREDECESSOR, 'replacement identity mismatch')
    for name in ('replacement_submission', 'terminal_readback', 'numeric_summary'):
        item = lineage[name]
        path = Path(item['path'])
        require(path.stat().st_size == item['bytes'] and digest(path) == item['sha256'], 'lineage evidence changed')
    submission = json.loads(Path(lineage['replacement_submission']['path']).read_text())
    receipt = json.loads(Path(lineage['terminal_readback']['path']).read_text())
    require(submission['old_task'] == lineage['old_predecessor'] and submission['task_id'] == PREDECESSOR, 'wrong replacement lineage')
    require(receipt['task_id'] == PREDECESSOR and receipt['status'] == 'completed'
            and receipt['full_registered_bytes_read_back'] is True
            and receipt['all46_factor_and_five_oracle_report_coverage_readback'] is True, 'replacement not qualified')


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify_lineage()
    prepared = json.loads((HERE / 'prepared-submission.json').read_text())
    for key, filename in prepared['upload_files'].items():
        spec = prepared['input_assets'][key]
        require(Path(filename).stat().st_size == spec['bytes']
                and digest(filename) == spec['sha256'], 'input changed: ' + key)
    require(digest(prepared['bootstrap_path']) == prepared['recipe']['bootstrap_sha256'],
            'bootstrap changed')
    plan = json.loads(Path(prepared['upload_files']['qualification-plan']).read_text())
    evidence = json.loads(args.evidence.read_text())
    result = build(prepared, plan, now=datetime.datetime.now(datetime.timezone.utc), **evidence)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
