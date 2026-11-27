"""Read the 216 process steps and verify the terminal activation-charge evidence."""
import io
import json
from pathlib import Path
import subprocess
import tarfile
from unit68_charge_216_stage import FOLDER,REMOTE,SSH,SPEC,digest,save_once

STATUS=r"""
import json,subprocess,time
from pathlib import Path
root=Path.cwd()
def health():
    return subprocess.check_output(['systemctl','--user','show','rbf-v2v-unit68-charge8-20261127.service','-p','ActiveState','-p','SubState','-p','ExecMainStatus','-p','Restart']).decode().splitlines()
rows=[]
for p in sorted((root/'result/steps').glob('rank-*.jsonl')):
    complete=p.read_bytes().split(b'\n')[:-1]
    if complete:
        r=json.loads(complete[-1])
        rows.append({k:r[k] for k in ('rank','pid','event','component','activations','total_activations','phase')})
print(json.dumps(dict(service=health(),ranks=rows,receipt=(root/'result/unit68-activation-charges.json').is_file(),time=time.time())))
"""


def status():
    r=subprocess.check_output([*SSH,f'cd {REMOTE} && python3 -'],input=STATUS.encode())
    print(r.decode().strip(),flush=True)
    return json.loads(r)


def collect():
    spec=json.loads(SPEC.read_bytes())
    logs=[f'steps/rank-{i}.jsonl' for i in range(8)]
    target='unit68-activation-charges.json'
    names=['index-readback.json',target,*logs]
    compressed=subprocess.check_output([*SSH,f"cd {REMOTE}/result && tar -czf - {' '.join(names)}"])
    with tarfile.open(fileobj=io.BytesIO(compressed),mode='r:gz') as tar:
        assert tar.getnames()==names and all(m.isfile() and m.size<48*1024**2 for m in tar)
        content={k:tar.extractfile(k).read() for k in names}
    r=json.loads(content[target])
    assert r['unit']==68 and r['workers']==8 and r['verified_per_activation'] is True
    assert r['archive']==spec['archive'] and r['database_sha256']==spec['database_sha256'] and r['manifest_sha256']==digest(SPEC.read_bytes())
    assert r['full_unit_acceptance'] is False and r['stage_sha256']==digest((FOLDER/'stage.json').read_bytes())
    assert r['index_readback_sha256']==digest(content['index-readback.json'])
    assert json.loads(content['index-readback.json'])['database_sha256']==r['database_sha256']
    assert r['events']==spec['case']['events'] and r['state_charges']>0
    assert [s['rank'] for s in r['rank_processes']]==list(range(8)) and len({s['pid'] for s in r['rank_processes']})==8
    assert sum(s['retained'] for s in r['rank_processes'])==r['retained_states']
    assert sum(s['activations'] for s in r['rank_processes'])==r['component_activations']
    for shard,log in zip(r['rank_processes'],logs):
        assert digest(content[log])==r['step_log_sha256'][Path(log).name]
        rows=list(map(json.loads,content[log].splitlines()))
        assert rows[0]['phase']=='start' and rows[-1]['phase']=='activations_complete'
        assert all((x['rank'],x['pid'],x['unit'],x['total_activations'])==(shard['rank'],shard['pid'],68,shard['activations']) for x in rows)
        assert [x['activations'] for x in rows if x['phase']=='verified_activation']==list(range(1,shard['activations']+1))
    dest=FOLDER/'readback'
    (dest/'steps').mkdir(parents=True,exist_ok=True)
    for name,raw in content.items():save_once(dest/name,raw)
    print('verified',digest(content[target]),{k:r[k] for k in ('events','component_activations','state_charges','retained_states')},flush=True)


if __name__=='__main__':
    if status()['receipt']:collect()
