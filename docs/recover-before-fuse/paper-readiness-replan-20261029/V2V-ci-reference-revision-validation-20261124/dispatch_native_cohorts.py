"""Use an idle L40S queue for the three cohorts waiting behind local recovery."""
import base64
import io
import json
from pathlib import Path
import tarfile
import time

from collect_revised_coverage import CoverageReader,metadata_for
from prepare_control_census import register_derived_task
from package_native_recovery import OUT
from read_native_metric_receipt import digest
from v2v_worker_batch import require_batch

ROOT=Path(__file__).resolve().parent
SAMPLE='31be3a524b6c4db6ba141849aa8f0d54'
NAME='V2V native merged vehicle formal recovery cohorts 2 3 8 in parallel'
QUEUE='GPU3-L40S'


def main():
    while not (OUT/'clearml-input-task.json').exists():
        time.sleep(10)
    if all((OUT/f'cohort{g}/independent-metrics.json').exists() for g in (2,3,8)):
        return
    data=json.loads((OUT/'clearml-input-task.json').read_bytes())
    package=json.loads((OUT/'clearml-recovery-package.json').read_bytes())
    c=CoverageReader()
    artifact=metadata_for(c.get_task(data['task']), data['key'])
    assert (artifact['hash'],artifact['content_size'])==(package['sha256'],package['bytes'])
    # This fixture produced exactly .425 for each of the three metrics on both validated hosts.
    fixture=Path('/private/var/folders/d1/86vj05ws3yq8tqfh1rkrwmnh0000gn/T/pytest-of-lbin/pytest-57/test_cli_world_to_native_metri0/converted-and-evaluated')
    assert json.loads((fixture/'historical-runtime-fixture/report.json').read_bytes())['metrics']==dict(AMOTA=.425,AMOTP=.425,sAMOTA=.425)
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz') as tar:
        for f in ('manifest.json','ground_truth.jsonl','predictions.jsonl','conversion-receipt.json'):
            tar.add(fixture/f,arcname='converted/'+f)
    program=(ROOT/'native_clearml_worker.py').read_text().replace('__INPUT_TASK__',data['task']).replace('__PACKAGE_SHA__',package['sha256']).replace('__FIXTURE__',base64.b64encode(buf.getvalue()).decode())
    parent=c.get_task(SAMPLE)
    task=register_derived_task(c,parent,NAME,'native_clearml_worker.py',program)
    require_batch(task)
    tid=task['id']
    (OUT/'native-clearml-compute-task.json').write_text(json.dumps(dict(task=tid,project=parent['project'],package=package['sha256'],cases=[2,3,8]),indent=2)+'\n')
    if task['status'] in ('queued','in_progress','completed'):
        return
    assert task['status']=='created'
    while True:
        rows=c._api('workers.get_all',{'last_seen':240})['workers']
        queues=c._api('queues.get_all',{'name':'^GPU3-L40S$'})['queues']
        q,=queues
        idle=[w['id'] for w in rows if 'L40S' in w['id'] and not w.get('task') and any(x['id']==q['id'] for x in w['queues'])]
        if idle and not q.get('entries'):
            c._api('tasks.enqueue',{'task':tid,'queue':q['id']})
            print('submitted',tid,'idle listeners',idle,flush=True)
            return
        time.sleep(30)


if __name__=='__main__':
    main()
