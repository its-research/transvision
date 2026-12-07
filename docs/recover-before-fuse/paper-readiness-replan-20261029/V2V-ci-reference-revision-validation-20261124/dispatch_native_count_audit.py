"""Dispatch nine independent native threshold-count audits from bound formal summaries."""
import base64
import json
from pathlib import Path
from collect_native_clearml import OUT,CoverageReader
from prepare_control_census import register_derived_task
from v2v_worker_batch import require_batch

ROOT=Path(__file__).resolve().parent
def main():
    data={}
    rel='AB3DMOT/results/v2v4real/rbf_vehicle/summary_car_average_eval3D.txt'
    for g in range(9):
        folder=OUT/f'cohort{g}/formal'
        report=json.loads((folder/'report.json').read_bytes())
        data[g]=dict(summary=base64.b64encode((folder/rel).read_bytes()).decode(),sha=report['artifacts'][rel],metrics=report['metrics'])
    program="""import base64,hashlib,json,os,re,tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from clearml import Task
CASES=list(range(9))
DATA=__DATA__
def run(g):
    item=DATA[g];raw=base64.b64decode(item['summary'])
    assert hashlib.sha256(raw).hexdigest()==item['sha']
    rows=[]
    lines=raw.decode().splitlines()
    for i,line in enumerate(lines):
        m=re.search(r'evaluation with confidence threshold ([-.0-9]+), recall ([.0-9]+)',line)
        if m:
            f=lines[i+2].split()
            ids,frag=int(f[5]),int(f[6]);tp,fp,fn=map(int,f[-3:])
            assert tp+fn==31419
            assert abs((1-(fn+fp+ids)/31419)-float(f[1]))<=0.0000500001
            rows.append(dict(confidence=m[1],recall=m[2],TP=tp,FP=fp,FN=fn,IDS=ids,Frag=frag,MOTP=f[2]))
    assert abs(sum(1-(r['FN']+r['FP']+r['IDS'])/31419 for r in rows)/40-item['metrics']['AMOTA'])<1e-12
    print('COUNT_STEP',g,len(rows),os.getpid(),flush=True)
    return dict(group=g,thresholds=rows,source_sha256=item['sha'],status='verified')
if __name__=='__main__':
    task=Task.init(project_name='Thesis/Recover-Before-Fuse/Inference',task_name='V2V native count audit',auto_connect_frameworks=False)
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(run,CASES))
    out=Path(tempfile.mkdtemp())/'native-counts.json'
    out.write_text(json.dumps(result,indent=2))
    assert task.upload_artifact('native-threshold-counts',out,wait_on_upload=True)
    task.close()
""".replace('__DATA__',repr(data)).replace('CASES=list(range(9))','CASES=[0,1,2,3,4,5,6,7,8]')
    c=CoverageReader();p=c.get_task('d6c93b6f6e8b429aaed97db6c44eefc4')
    t=register_derived_task(c,p,'V2V nine cohort FP FN IDS Frag independent four-process audit','native_count_audit.py',program)
    require_batch(t)
    q,=c._api('queues.get_all',{'name':'^GPU4-5090$'})['queues']
    if t['status']=='created':c._api('tasks.enqueue',{'task':t['id'],'queue':q['id']})
    (ROOT/'remaining-experiments-dispatch.json').write_text(json.dumps(dict(task=t['id'],groups=9,processes=4,queue=q['id']),indent=2))
    print(t['id'])
if __name__=='__main__':main()
