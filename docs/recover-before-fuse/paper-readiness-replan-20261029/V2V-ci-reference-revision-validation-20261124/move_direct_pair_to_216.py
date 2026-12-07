"""Hand the unstarted direct-CI pair to the admitted 216 runner exactly once."""
import fcntl
import json
import re
import subprocess

from prepare_control_census import ClearML, digest, encoded, save_once
from prepare_direct_ci_batches import validate_admission
from queue_pending_a100_quartets import placement
from stage_direct_pair_216 import BASE, FOLDER, REG, ROOT, SERVICE, external

ROUTE=FOLDER/'placement.json'
WORKER='ssh216:lbin-LEGION-REN7000K-26IOB'


def read_remote(path):
    return external('cat '+BASE+'/'+path,stdout=subprocess.PIPE).stdout


def move():
    c=ClearML()
    stage=(FOLDER/'stage.json').read_bytes()
    pre=read_remote('result/preflight.json')
    admit=read_remote('result/direct-ci-worker-admission.json')
    p=json.loads(pre)
    assert read_remote('inputs/stage.json')==stage and read_remote('result/admit.exit').strip()==b'0'
    assert p['worker']==WORKER and p['units']==REG['units']==[8,26] and p['source_sha256']==REG['source_sha256']
    assert p['stage_sha256']==digest(stage) and p['runner_sha256']==digest((FOLDER/'run.py').read_bytes()) and p['admission_sha256']==digest(admit)
    assert read_remote('inputs/launch.py')==(FOLDER/'launch.py').read_bytes()
    admission=json.loads(admit)
    attempt='ssh216:units8-26-direct-ci-20261127'
    catalog=json.loads((ROOT/'direct-ci-catalog.json').read_bytes())
    validate_admission(admission,dict(id=attempt,last_worker=WORKER),dict(units=[8,26],placement_workers=[WORKER]),
                       {r['unit']:r for r in catalog['units']},json.loads((ROOT/'direct-ci-batch-tasks.json').read_bytes())['package_sha256'],
                       json.loads(stage)['refs']['sample.json']['sha256'])
    save_once(FOLDER/'preflight.json',pre)
    save_once(FOLDER/'direct-ci-worker-admission.json',admit)
    route=dict(units=REG['units'],source_task=REG['task'],registered_source_sha256=REG['source_sha256'],
               worker=WORKER,service=SERVICE,attempt=attempt,remote_path=BASE,admission_sha256=digest(admit),original_queue=REG['queue_id'])
    def status():
        return c._api('tasks.get_by_id',dict(task=REG['task']))['task']
    with (ROOT/'sample-task-registration.json').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        job=status()
        q=placement(c)
        live=c._api('tasks.get_all',dict(project=[job['project']],name='(?i)V2V',status=['queued','in_progress'],only_fields=['name','id','status']))['tasks']
        assert not [t for t in live if t['id']!=REG['task'] and re.search(r'(?<![0-9a-z])(8|26)(?![0-9a-z])',t['name'],re.I)]
        assert q['id']==REG['queue_id'] and digest(job['script']['diff'].encode())==REG['source_sha256']
        assert not job.get('last_worker') and not job['execution'].get('artifacts')
        if job['status']=='queued':
            assert REG['task'] in [r['task'] for r in q['entries']]
            c._api('tasks.dequeue',dict(task=REG['task']))
        else:
            assert job['status']=='created' and ROUTE.is_file()
        assert status()['status']=='created' and REG['task'] not in [r['task'] for r in placement(c)['entries']]
        save_once(ROUTE,encoded(route))
        external(f"""set -eu
cd {BASE}
if test "$(systemctl --user show {SERVICE} -p LoadState --value)" = not-found; then
 test ! -e result/run.log
 systemd-run --user --unit={SERVICE} --property=Type=exec --property=RemainAfterExit=yes --property=Restart=no --property=Nice=10 --property=CPUWeight=20 --property=MemoryMax=14G /usr/bin/python3 -Bu {BASE}/inputs/launch.py run
fi
systemctl --user show {SERVICE} -p ActiveState -p SubState -p MainPID""")
    print('216 owns units 8 and 26',flush=True)


if __name__=='__main__':
    move()
