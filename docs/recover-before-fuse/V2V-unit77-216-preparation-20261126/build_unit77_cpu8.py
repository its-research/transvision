"""Build unit 77's CPU8 entry from the SHA-pinned CPU4 entry on 216."""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path('/run/media/lbin/data/recover-before-fuse/V2V-unit77')
CPU8 = 8
INPUTS = {
    'formal_with_steps.py': 'b316258ff692fa4c346ffd7c241241ae71474b369bd54da3dad9ab8d280160a9',
    'unit77_steps.py': '309bcaa8a3810955fd556e35da8908a994c589fecb9541fdae90aa53df0b886a',
    'sitecustomize.py': 'a66c951f9f9e1b67b7dbbbffa27aeb14b554d7a02bba9d0a728ecc549b0eed3b',
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def replace_one(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Unexpected source match count for {old!r}')
    return text.replace(old, new, 1)


def build(directory):
    sources = {}
    for name, pin in INPUTS.items():
        raw = (ROOT/'unit77-step-entry-once'/name).read_bytes()
        if sha(raw) != pin:
            raise ValueError(f'Original source SHA differs: {name}')
        sources[name] = raw.decode()

    steps = sources['unit77_steps.py']
    steps = replace_one(steps, 'STATES, EVENTS = 83753, 310',
                        f'WORKERS = {CPU8}\nSTATES, EVENTS = 83753, 310')
    for old, new in (
        ("parent.f_locals['workers'] != 4", "parent.f_locals['workers'] != WORKERS"),
        ("parent.f_locals['rank'] not in range(4)", "parent.f_locals['rank'] not in range(WORKERS)"),
        ("for rank in range(4):", "for rank in range(WORKERS):"),
        ("assert len(ranks)==4", "assert set(ranks)==set(range(WORKERS))"),
        ("writer=Writer(directory,'a'*32)", "writer=Writer(directory,'a'*32)\n        rank=WORKERS-1"),
        ("_verify_worker(1,4)", "_verify_worker(rank,WORKERS)"),
        ("directory/'rank-1.jsonl'", "directory/f'rank-{rank}.jsonl'"),
    ):
        steps = replace_one(steps, old, new)
    sources['unit77_steps.py'] = steps

    entry = sources['formal_with_steps.py']
    for old, new in (
        ("OUT = ROOT / 'unit77-bounded-steps-production-once'",
         f"WORKERS = {CPU8}\nOUT = ROOT / 'unit77-bounded-steps-cpu8-cgroup-production-once'"),
        ("'rbf-v2v-unit77-bounded-steps.service'", "'rbf-v2v-unit77-bounded-steps-cpu8-cgroup.service'"),
        (INPUTS['unit77_steps.py'], sha(steps.encode())),
        ("def make_validator(original):", "def make_validator(original, workers=4):"),
        ("    scope = dict(vars(original), SOURCES={**original.SOURCES, 'parallel_fresh_state.py': ENGINE})",
         """    edits = (
        ('("workers", 4)', '("workers", NUM_WORKERS)'),
        ('("workers_used", 4)', '("workers_used", NUM_WORKERS)'),
        ('len(pids) == 4', 'len(pids) == NUM_WORKERS'),
        ('len(set(pids)) == 4', 'len(set(pids)) == NUM_WORKERS'),
        ('"Four distinct process IDs are required"', '"Unexpected number of distinct process IDs"'),
        ('len(counts) == 4', 'len(counts) == NUM_WORKERS'),
        ('len(shards) == 4', 'len(shards) == NUM_WORKERS'),
        ('"Four shard receipts are required"', '"Unexpected number of shard receipts"'),
        ('list(range(4))', 'list(range(NUM_WORKERS))'),
        ('shard["workers"] == 4', 'shard["workers"] == NUM_WORKERS'),
    )
    for old, new in edits:
        assert source.count(old) == 1
        source = source.replace(old, new, 1)
    scope = dict(vars(original), NUM_WORKERS=workers,
                 SOURCES={**original.SOURCES, 'parallel_fresh_state.py': ENGINE})"""),
        ("    def verify_report(report):", "    def verify_report(report, execution_validator=verify):"),
        ("        verify(ex, report['result'], inspector, sig)", "        execution_validator(ex, report['result'], inspector, sig)"),
        ("    return verify_report, after['cgroup_peak_bytes']",
         """    verify_cpu8 = make_validator(original, WORKERS)
    try:
        verify_report(bounded, verify_cpu8)
    except ValueError:
        pass
    else:
        raise AssertionError('CPU4 proof was accepted as a CPU8 result')
    return lambda report: verify_report(report, verify_cpu8), after['cgroup_peak_bytes']"""),
        ("math.ceil(2*peak*scale)", "math.ceil(2*peak*scale*WORKERS/4)"),
        ("    cur = leaf\n", "    cur = leaf\n    cpu_hierarchy = []\n"),
        ("""        quota, period = (cur/'cpu.max').read_text().split()
        if quota!='max': cpu=min(cpu,int(quota)/int(period))""",
         """        try:
            quota, period = (cur/'cpu.max').read_text().split()
        except FileNotFoundError:
            # The parent controls which resource controllers its children receive.
            parent_controllers = (cur.parent/'cgroup.subtree_control').read_text().split()
            if 'cpu' in parent_controllers or 'cpu' in (cur/'cgroup.controllers').read_text().split():
                raise
            cpu_hierarchy.append(dict(path=str(cur), cpu_controller_delegated=False))
        else:
            if quota != 'max':
                cpu=min(cpu, int(quota)/int(period))
            cpu_hierarchy.append(dict(path=str(cur), quota=quota, period=int(period)))"""),
        ("admission=dict(cpu_slots=cpu,", "admission=dict(workers=WORKERS, cpu_hierarchy=cpu_hierarchy, cpu_slots=cpu,"),
        ("assert cpu>=4 and mem>=required", "assert cpu>=WORKERS and mem>=required"),
        ("V2V_FRESH_STATE_PROCESSES='4'", "V2V_FRESH_STATE_PROCESSES=str(WORKERS)"),
        ("negative_controls_passed=3,", "negative_controls_passed=4, workers=WORKERS,"),
    ):
        entry = replace_one(entry, old, new)
    sources['formal_with_steps.py'] = entry

    manifest = {}
    for name, text in sources.items():
        path = directory/name
        compile(text, str(path), 'exec')
        data = text.encode()
        with path.open('xb') as f:
            f.write(data)
        manifest[name] = sha(data)
    return manifest


if __name__ == '__main__':
    if sys.platform != 'linux':
        raise RuntimeError('Run the builder on 216')
    print(json.dumps(build(Path(__file__).resolve().parent), indent=2))
