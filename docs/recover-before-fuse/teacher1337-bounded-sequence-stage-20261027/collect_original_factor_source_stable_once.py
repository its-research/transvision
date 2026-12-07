"""Read back the named four-case factor job; never start or retry calculations."""
from pathlib import Path
import argparse
import base64
import datetime
import hashlib
import json
import math
import shlex
import subprocess

P = Path(__file__).resolve().parent
PREP = P/'original-four-raw-factor-first-pass-preparation-20261028'
ROOT = '/home/lbin/rbf-original1337-four-raw-factor-source-stable-20261028'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


REMOTE = r'''
from pathlib import Path
import json,subprocess,hashlib,base64,time
r=Path('/home/lbin/rbf-original1337-four-raw-factor-source-stable-20261028')
d=json.loads(subprocess.check_output(['docker','inspect',r.name],text=True))[0]
proof={'at':time.time(),'Id':d['Id'],'Image':d['Image'],'State':d['State'],
 'HostConfig':{k:d['HostConfig'].get(k) for k in ['CpuQuota','CpuPeriod','NanoCpus','Memory','MemorySwap','CpusetCpus','PidsLimit']},
 'Config_Cmd':d['Config']['Cmd'],'User':d['Config']['User']}
if d['State']['Running']:
 proof['logs']=subprocess.check_output(['docker','logs','--tail','8',r.name],stderr=subprocess.STDOUT,text=True)
 print(json.dumps(proof));raise SystemExit(0)
assert d['State']['Status'] in ('exited','dead')
names={'started.json','result.json','terminal.json','failure.json'}|{'factor-'+s+'.json' for s in ['0078','0087','0084','0077']}
files={}
for path in sorted((r/'output').iterdir()):
 assert path.is_file() and not path.is_symlink() and path.name in names
 raw=path.read_bytes();assert len(raw)<1024**2
 files['output/'+path.name]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'data':base64.b64encode(raw).decode()}
for name in ['human-authorization.json','launch-admission.json','launch-observation.json']:
 raw=(r/name).read_bytes();assert len(raw)<1024**2
 files[name]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'data':base64.b64encode(raw).decode()}
raw=subprocess.check_output(['docker','logs',r.name],stderr=subprocess.STDOUT);assert len(raw)<1024**2
files['container.log']={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'data':base64.b64encode(raw).decode()}
proof['files']=files
proof['source_pins']={n:hashlib.sha256((r/n).read_bytes()).hexdigest() for n in ['runner.py','contract.json','frozen-factor-collector.py']}
print(json.dumps(proof))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    assert a.output.is_absolute() and a.output.is_relative_to('/Volumes/Data/test/recover-before-fuse')
    assert not any(x.is_symlink() for x in (a.output, *a.output.parents))
    a.output.mkdir(exist_ok=False)
    response = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)], capture_output=True, text=True)
    save(a.output/'SSH-observation.json', dict(exit_code=response.returncode, stderr=response.stderr))
    assert response.returncode == 0, response.stderr
    data = json.loads(response.stdout)
    assert data['Image'] == 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
    for key in ('CpuQuota','CpuPeriod','NanoCpus','Memory','MemorySwap'):
        assert data['HostConfig'][key] == 0
    assert not data['HostConfig']['CpusetCpus'] and data['HostConfig']['PidsLimit'] is None
    assert data['User'] == '1000:1000'
    if data['State']['Running']:
        save(a.output/'running-observation.json', data)
        print(json.dumps(dict(running=True, accepted=False, automatic_retry=False)))
        return
    for name, record in data['files'].items():
        raw = base64.b64decode(record.pop('data'))
        assert len(raw) == record['bytes'] and hashlib.sha256(raw).hexdigest() == record['sha256']
        destination = a.output/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as stream:
            stream.write(raw)
        assert sha(destination) == record['sha256']
    save(a.output/'complete-output-SHA-readback.json', data)
    assert data['State']['ExitCode'] == 0 and not data['State']['OOMKilled'], 'Failure preserved; no automatic retry'
    repair = json.loads((PREP/'source-stable-repair-preparation.json').read_bytes())
    assert data['source_pins'] == {'runner.py':repair['new_runner_SHA'],
        'contract.json':repair['new_contract_SHA'], 'frozen-factor-collector.py':repair['frozen_whole_source_SHA']}
    contract = json.loads(Path(repair['new_contract']).read_bytes())
    auth = json.loads((a.output/'human-authorization.json').read_bytes())
    assert auth == json.loads((PREP/'source-stable-direct-human-once-authorization.json').read_bytes())
    assert auth['approved'] and auth['execution_count'] == 1 and auth['direct_human_reply_received']
    admission = json.loads((a.output/'launch-admission.json').read_bytes())
    assert admission['authorization_sha256'] == sha(a.output/'human-authorization.json')
    terminal = json.loads((a.output/'output/terminal.json').read_bytes())
    assert terminal['failure'] is None and terminal['automatic_retry'] is False
    result = json.loads((a.output/'output/result.json').read_bytes())
    assert result['source_task'] == contract['source_task'] and result['seed'] == 1337
    assert result['frozen_factor_source_SHA'] == repair['frozen_whole_source_SHA']
    assert result['frozen_factor_function_source_SHA'] == repair['frozen_function_source_SHA']
    expected = {r['sequence']:r for r in contract['cases']}
    assert len(result['cases']) == len(expected) == 4
    assert {r['sequence'] for r in result['cases']} == set(expected)
    for row in result['cases']:
        sid = row['sequence']
        assert row == json.loads((a.output/'output'/('factor-'+sid+'.json')).read_bytes())
        assert row['original_database_SHA'] == expected[sid]['original_database_SHA']
        factor = row['original_factor_report']
        assert factor['rows'] == expected[sid]['observations'] and factor['atol'] == factor['rtol'] == 1e-4
        assert math.isfinite(factor['max_abs_error']) and factor['max_abs_error'] >= 0
        assert row['teacher_target_oracles_reexecuted'] is False
    assert sum(r['original_factor_report']['rows'] for r in result['cases']) == result['total_rows'] == 4590
    assert result['complete46_forward_reference_rows'] == 229212 and result['full46_accepted'] is False
    proof = dict(at=datetime.datetime.now().astimezone().isoformat(),
        seed=1337, sequences=sorted(expected), rows=4590, all_original_1e4_factor_checks_passed=True,
        cases=result['cases'], all_output_bytes_SHA_read_back=True, container_exit_code=0,
        source_pins=data['source_pins'], original_ATOL_RTOL=[1e-4,1e-4],
        elapsed_seconds=terminal['elapsed_seconds'], source_and_failed_results_preserved=True,
        teacher_target_oracles_reexecuted=False, new_resource_caps=False,
        A100_teacher_modified=False, full46_accepted=False, priority_training_admitted=False)
    save(a.output/'qualified-four-sequence-factor-readback.json', proof)
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
