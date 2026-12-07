"""Fetch small terminal comparison records with raw-byte SHA verification."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
REMOTE = '/home/lbin/rbf-jump-decoder-three-record-comparison-v2-20261015'
QUERY = r'''
import base64,hashlib,json
from pathlib import Path
r=Path('/home/lbin/rbf-jump-decoder-three-record-comparison-v2-20261015')
assert not Path('/proc/982573').exists()
names=['comparison.json','harness.log']
for mode in ['baseline','candidate']:
 names += [mode+'/output/profile.json',mode+'/supervision/supervisor-terminal.json',mode+'/supervision/container.log',mode+'/supervision/guard/terminal.json']
result={}
for name in names:
 raw=(r/name).read_bytes();assert len(raw)<2*1024**2
 result[name]={'base64':base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
old=Path('/home/lbin/rbf-jump-decoder-three-record-comparison-20261015')
for name in ['harness.log','baseline/supervision/container.log','baseline/supervision/supervisor-terminal.json']:
 raw=(old/name).read_bytes();assert len(raw)<2*1024**2
 result['prior-failure/'+name]={'base64':base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
print(json.dumps(result))
'''


if __name__ == '__main__':
    out = HERE / 'jump-decoder-comparison-readback-v2-20261015'
    assert not out.exists()
    run = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -c '+shlex.quote(QUERY)],
        capture_output=True,text=True,timeout=25)
    run.check_returncode()
    value = json.loads(run.stdout)
    decoded = {}
    for name, spec in value.items():
        raw = base64.b64decode(spec['base64'], validate=True)
        assert len(raw) == spec['bytes'] and hashlib.sha256(raw).hexdigest() == spec['sha256']
        decoded[name] = raw
    comparison = json.loads(decoded['comparison.json'])
    assert comparison['original_results_byte_equal'] is True
    canonical = lambda value: json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    reports = []
    for mode in ['baseline','candidate']:
        report = json.loads(decoded[mode+'/output/profile.json'])
        terminal = json.loads(decoded[mode+'/supervision/supervisor-terminal.json'])
        guard = json.loads(decoded[mode+'/supervision/guard/terminal.json'])
        assert terminal['final_state']['ExitCode'] == 0 and not terminal['final_state']['Running']
        assert terminal['final_state']['OOMKilled'] is False
        assert len(report['records']) == 3 and report['witness_reads'] == 6
        assert report['scientific_acceptance'] is False
        assert report['database_sha256'] == '36a488223666ccdce415a3ff59e02a37d6a283d61b0871aaba80cf57ed6521d9'
        reports.append(report)
    assert canonical([v['frozen_result'] for v in reports[0]['records']]) == canonical([v['frozen_result'] for v in reports[1]['records']])
    out.mkdir()
    for name, raw in decoded.items():
        path=out/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
    summary = dict(comparison, remote_root=REMOTE,
        metadata={name:{k:v for k,v in spec.items() if k!='base64'} for name,spec in value.items()},
        prior_failure='Synthetic temporary directory unavailable on read-only root; corrected to existing writable output before actual input access.',
        whole_sequence_feasibility_established=False, candidate_deployment_ready=False)
    (out/'readback-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='metadata'}))
