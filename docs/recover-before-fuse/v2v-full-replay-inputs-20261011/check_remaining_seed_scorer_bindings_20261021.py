"""Metadata-only negative controls; no model load, replay or CUDA execution."""
import copy
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    results=[]
    for seed in (1337,3407):
        root=HERE/f'full-scorer-seed{seed}-candidate-20261021'
        receipt=json.loads((HERE/f'A100-complete-scorer-payload-seed{seed}-20261021.json').read_text())
        plan_path=Path(receipt['plan']);assert sha(plan_path)==receipt['plan_sha256']
        plan=json.loads(plan_path.read_text())
        source=root/'verify_complete_cache_CUDA.py'
        assert sha(source)==plan['payload_members']['verify_cache_scores.py']['sha256']
        spec=importlib.util.spec_from_file_location(f'bind_seed{seed}',source)
        verifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(verifier)
        full=verifier.expected_events(plan)
        assert len(full)==27 and sum(map(len,full.values()))==5979
        checks=['full_real_schedule_27_cases_5979_events']
        changes=[
            ('foreign_plan_seed',lambda p:p.update(seed=2027)),
            ('foreign_case_seed',lambda p:p['cases'][0].update(seed=2027)),
            ('foreign_checkpoint',lambda p:p['cases'][0]['checkpoint'].update(sha256='0'*64)),
            ('omitted_delay',lambda p:p['cases'].pop()),
            ('duplicate_delay',lambda p:p['cases'].__setitem__(1,copy.deepcopy(p['cases'][0]))),
            ('unbound_schedule_bytes',lambda p:p['cases'][0]['schedule'].update(sha256='0'*64)),
            ('missing_sequence',lambda p:p['sequences'].pop()),
        ]
        for name,mutate in changes:
            bad=copy.deepcopy(plan);mutate(bad)
            try:verifier.expected_events(bad)
            except (AssertionError,KeyError):checks.append(name)
            else:raise AssertionError('Invalid binding accepted: '+name)
        results.append(dict(seed=seed,checks=checks,checks_passed=len(checks),plan_sha256=sha(plan_path),verifier_sha256=sha(source)))
    report=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),seeds=results,model_executed=False,scientific_acceptance=False)
    target=HERE/'remaining-seed-scorer-binding-controls-20261021.json'
    target.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

if __name__=='__main__':main()
