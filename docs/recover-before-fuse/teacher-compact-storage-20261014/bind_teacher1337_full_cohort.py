"""Bind expected full cohort to live registered metadata and original events.

This produces a coverage contract only. All per-rank readback and numerical
acceptance fields remain false until independent result receipts are joined.
"""
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent/'teacher-authorized-restart-20261011'
R = Path('/Volumes/Data/test/recover-before-fuse')
FROZEN = R/'source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005'
COLLECTOR_SHA = '6186a90746ee0439a7a4815fa0747fc7b322b607b8bc9bd990045fb542f0ec98'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def main():
    out = HERE/'teacher1337-full-cohort-coverage-contract.json'
    assert not out.exists(), 'prior full-cohort contract preserved'
    source = FROZEN/'collect_final_refit_capacity_teacher.py'
    assert digest(source.read_bytes()) == COLLECTOR_SHA
    sys.path.insert(0, str(FROZEN))
    spec = importlib.util.spec_from_file_location('unchanged_teacher_cohort_collector', source)
    collector = importlib.util.module_from_spec(spec); spec.loader.exec_module(collector)
    from clearml import Task
    task = Task.get_task(task_id='da292c8e4a084b689f8b1daedbc42cbd')
    assert str(task.status) == 'completed'
    registered = {k: {'bytes':v.size, 'sha256':v.hash} for k,v in task.artifacts.items()}
    assert set(registered) == collector.artifact_keys(8)
    folder = ORIGINAL/'metadata-readback-20261014'
    for name in ['receipt', 'exclusive-source-manifest']:
        raw = (folder/(name+'.json')).read_bytes()
        assert registered[name] == {'bytes':len(raw), 'sha256':digest(raw)}
    receipt = json.loads((folder/'receipt.json').read_bytes())
    params = task.get_parameters()
    plan = json.loads(params['General/plan'])
    job = next(j for j in json.loads((ORIGINAL/'submission.json').read_bytes())['jobs'] if j['task_id']==task.id)
    assert digest(canonical(plan)) == params['General/recipe_sha256'] == job['recipe_sha256']
    assert digest(task.data.script.diff.encode()) == job['producer_sha256'] == plan['bootstrap_sha256']
    # The frozen producer appends this extraction locator at bootstrap line145.
    # The unchanged collector's validate_rank_report already distinguishes it
    # from the registered algorithm plan. No other field is ignored here.
    assert receipt['plan'] == dict(plan, cache_relative_root='cache/cache-v2')
    path = R/'artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed1337/events.json'
    raw = path.read_bytes()
    assert (len(raw), digest(raw)) == (plan['events']['bytes'], plan['events']['sha256'])
    events = json.loads(raw)['events']
    assert len(events) == len({(e['sequence_id'],e['event_id']) for e in events}) == 7445
    sequences = sorted({e['sequence_id'] for e in events}); assert len(sequences) == 46
    groups = {s:[e for e in events if e['sequence_id']==s] for s in sequences}
    collector.validate_rank_report(receipt, task.id, plan, sequences, groups)
    ranks = []
    for rank in sorted(receipt['ranks'], key=lambda r:r['rank']):
        key = 'replay-rank'+str(rank['rank'])
        ranks.append({'rank':rank['rank'], 'artifact':key, **registered[key],
                      'expected_sequences':[{'sequence_id':s['sequence_id'],
                          'events':len(groups[s['sequence_id']]),
                          'events_sha256':digest(canonical(groups[s['sequence_id']]))}
                          for s in rank['sequences']],
                      'original_archive_full_readback_accepted':False,
                      'independent_numeric_accepted':False})
    assert digest(source.read_bytes()) == COLLECTOR_SHA
    result = {'kind':'teacher1337_full_original_cohort_coverage_contract_v1',
              'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'task_id':task.id, 'status':str(task.status), 'recipe_sha256':job['recipe_sha256'],
              'producer_sha256':job['producer_sha256'], 'registered_artifacts':registered,
              'metadata_registered_bytes_verified':True,
              'original_events_file':str(path), 'original_events_sha256':digest(raw),
              'required_sequences':46, 'required_events':7445, 'ranks':ranks,
              'registered_bytes_total':sum(s['bytes'] for s in registered.values()),
              'rank_scope_verifier':{'path':str(source),'sha256':COLLECTOR_SHA,
                                     'function':'validate_rank_report'},
              'receipt_only_runtime_locator':'cache/cache-v2',
              'scientific_acceptance':False, 'full_teacher_target_acceptance':False,
              'scope':'Full expected cohort only. Requires eight separate archive SHA readbacks, storage fidelity, native commit/factor binding, all numerical sequence results, and final original provenance admission.'}
    with out.open('x') as dst:json.dump(result,dst,indent=2)
    print(json.dumps({'path':str(out),'sha256':digest(out.read_bytes()),
                     'required_sequences':46,'required_events':7445,
                     'registered_bytes_total':result['registered_bytes_total'],
                     'ranks':[{'rank':r['rank'],'bytes':r['bytes'],
                               'sequences':len(r['expected_sequences']),
                               'events':sum(s['events'] for s in r['expected_sequences'])} for r in ranks]}))


if __name__ == '__main__':main()
