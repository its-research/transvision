import hashlib,json,time
from pathlib import Path
from collect_native_clearml import CoverageReader,metadata_for
ROOT=Path(__file__).resolve().parent

def main():
    reg=ROOT/'trackeval-nine-dispatch.json'
    while not reg.exists():time.sleep(15)
    jobs=json.loads(reg.read_text());c=CoverageReader()
    out=ROOT/'trackeval-readbacks';out.mkdir(exist_ok=True)
    while True:
        completed=[]
        for job in jobs:
            task=c._api('tasks.get_by_id',{'task':job['task']})['task']
            keys={a['key'] for a in task['execution']['artifacts']}
            for key in ['adapter-validation']+[f'trackeval-{g}' for g in job['groups']]:
                if key not in keys:continue
                path=out/(job['task']+'-'+key+'.json')
                if not path.exists():
                    a=metadata_for(task,key);raw=c.read_artifact(a)
                    assert hashlib.sha256(raw).hexdigest()==a['hash']
                    r=json.loads(raw)
                    if key.startswith('trackeval-'):
                        assert r['group'] in job['groups'] and r['frames']==1993
                        assert len(r['per_sequence'])==9
                        assert all(0<=r['metrics'][k]<=1 for k in ('HOTA','AssA','DetA','IDF1'))
                    path.write_bytes(raw)
                if key.startswith('trackeval-'):completed.append(int(key.split('-')[1]))
            print(task['id'],task['status'],completed,flush=True)
            if task['status'] in ('failed','stopped'):raise RuntimeError(task['status'])
        if len(set(completed))==9:return
        time.sleep(30)
if __name__=='__main__':main()
