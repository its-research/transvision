"""Prepare three fresh whole-plan scans; never launch or select a winner."""
import argparse, hashlib, json
from pathlib import Path

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    a = argparse.ArgumentParser()
    for name in ('plan', 'plan-sha256', 'scan-source', 'scan-source-sha256', 'python', 'evaluator-python', 'output-root', 'manifest'):
        a.add_argument('--' + name, required=True)
    v = a.parse_args()
    plan, scan = Path(v.plan).resolve(), Path(v.scan_source).resolve()
    if digest(plan) != v.plan_sha256 or digest(scan) != v.scan_source_sha256:
        raise ValueError('Pinned plan/source bytes differ')
    data = json.loads(plan.read_bytes())
    if data['selection_split'] != 'train' or data.get('fixture') is not False:
        raise ValueError('Real frozen train plan required')
    jobs = data['jobs']
    ids = [j['id'] for j in jobs]
    if not jobs or len(ids) != len(set(ids)):
        raise ValueError('Unique complete plan jobs required')
    for candidate in {j['candidate'] for j in jobs}:
        if sorted(j['seed'] for j in jobs if j['candidate'] == candidate) != [1337, 2027, 3407]:
            raise ValueError('Every candidate requires all original seeds')
    root = Path(v.output_root).absolute()
    if root.exists():
        raise ValueError('Preserve previous run root')
    commands = []
    for repeat in (1, 2, 3):
        commands.append({'repeat': repeat, 'command': [v.python, str(scan), 'run', '--plan', str(plan), '--plan-sha256', v.plan_sha256, '--output', str(root / ('repeat-' + str(repeat))), '--python', v.python, '--evaluator-python', v.evaluator_python]})
    result = {'kind': 'three_fresh_complete_scan_command_candidate', 'plan_sha256': v.plan_sha256, 'scan_source_sha256': v.scan_source_sha256, 'jobs_per_repeat': ids, 'commands': commands, 'execution_started': False, 'formal_I_accepted': False, 'automatic_retry': False, 'selection_performed': False, 'execution_gates': ['physical isolated resource admission before every repeat', 'identical hardware, threads, warmup and all model bytes', 'stop on any failed repeat; preserve outputs', 'independent full results and cross-repeat hardware qualification before selection']}
    with Path(v.manifest).open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')

if __name__ == '__main__':
    main()
