"""Read back distinct cost repeats without treating model seeds as repeats."""
import hashlib
import json
import math
from pathlib import Path
import re

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def collect(root, receipt_sha256):
    root = Path(root).resolve()
    if sha(root/'receipt.json') != receipt_sha256:
        raise ValueError('scan receipt SHA differs')
    receipt = json.loads((root/'receipt.json').read_bytes())
    if sha(root/'runtime.json') != receipt['runtime_sha256']:
        raise ValueError('runtime SHA differs')
    runtime = json.loads((root/'runtime.json').read_bytes())
    system = runtime['system']
    if system not in ('Darwin','Linux'):
        raise ValueError('native RSS units unsupported on this system')
    groups = {}; seen = set()
    for job in receipt['jobs']:
        name = job['id']
        match = re.fullmatch(r'([a-z0-9_-]+)-resource-repeat-([1-9][0-9]*)-(1337|2027|3407)',name)
        if not match or name in seen:
            raise ValueError('explicit unique candidate/repeat/seed required')
        seen.add(name)
        for relative, pin in job['files'].items():
            path = root/name/relative
            if not path.resolve().is_relative_to(root/name) or sha(path) != pin:
                raise ValueError('registered repeat file SHA differs')
        resources = json.loads((root/name/'replay/resources.json').read_bytes())
        replay = json.loads((root/name/'replay/receipt.json').read_bytes())
        if replay['status'] != 'software_replay_completed' or replay['fixture'] != receipt['fixture']:
            raise ValueError('incomplete or mixed repeat')
        latency = resources['latency']
        if latency['events'] != replay['completed_events'] or not latency['events']:
            raise ValueError('latency frame coverage differs')
        for field in ('p50_seconds','p95_seconds','maximum_seconds'):
            value = latency[field]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
                raise ValueError('invalid raw repeat latency')
        rss = replay['peak_rss_native_units']
        if isinstance(rss,bool) or not isinstance(rss,(int,float)) or not math.isfinite(rss) or rss<=0:
            raise ValueError('invalid native peak RSS')
        key = (match[1],int(match[3]))
        groups.setdefault(key,[]).append(dict(resource_repeat=int(match[2]),configuration_sha256=job['files']['configuration.json'],latency=latency,peak_rss_native_units=rss,peak_rss_bytes=rss*(1024 if system=='Linux' else 1),peak_rss_unit_system=system,peak_rss_scope=replay['peak_rss_scope'],files=job['files']))
    rows = []
    for (candidate,seed), repeats in sorted(groups.items()):
        repeats.sort(key=lambda x:x['resource_repeat'])
        if len(repeats)<3 or [x['resource_repeat'] for x in repeats]!=list(range(1,len(repeats)+1)):
            raise ValueError('three complete consecutive resource repeats required')
        if len({x['configuration_sha256'] for x in repeats})!=1:
            raise ValueError('configuration differs between resource repeats')
        rows.append(dict(candidate=candidate,trained_seed=seed,repeats=repeats))
    if not rows or any({seed for c,seed in groups if c==candidate}!={1337,2027,3407} for candidate,_ in groups):
        raise ValueError('complete three-trained-seed coverage required')
    return dict(kind='resource_repeat_independent_readback_v1',fixture=receipt['fixture'],runtime_sha256=receipt['runtime_sha256'],runtime=runtime,groups=rows,repeat_percentiles_retained_individually=True,pooled_percentiles_computed=False,same_hardware_isolation_verified=False,formal_I_complete=False)
