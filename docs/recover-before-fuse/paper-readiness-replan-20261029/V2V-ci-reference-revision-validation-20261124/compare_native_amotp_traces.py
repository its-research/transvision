"""Identify the first divergent matched pair, threshold sum, and final accumulation."""
import gzip
import json
import shutil
import struct
import tarfile
import time
from itertools import zip_longest
from urllib.request import Request

from collect_native_clearml import OUT, CoverageReader, digest, metadata_for

BASE=OUT/'cohort3/5090-diagnostic'
ROW=struct.Struct('>4i3d')


def get(c,t,key,path):
    a=metadata_for(t,key)
    if path.exists() and digest(path)==a['hash']:
        return
    tmp=path.with_suffix('.download')
    with c.opener.open(Request(a['uri'],headers={'Authorization':c.authorization}),timeout=180) as src,tmp.open('wb') as dst:
        shutil.copyfileobj(src,dst)
    assert digest(tmp)==a['hash']
    tmp.replace(path)


def inspect_pair(a,b):
    first={}
    count=0
    with gzip.open(a,'rb') as x,gzip.open(b,'rb') as y:
        for i,(left,right) in enumerate(zip_longest(ROW.iter_unpack(x.read()),ROW.iter_unpack(y.read()))):
            assert left is not None and right is not None
            if left[:4]!=right[:4]:
                first.setdefault('association',dict(row=i,original=left[:4],worker=right[:4]))
            for k,field in enumerate(('cost','overlap','prior_sum'),4):
                if left[k]!=right[k] and field not in first:
                    first[field]=dict(row=i,ids=left[:4],original=left[k].hex(),worker=right[k].hex())
            count+=1
    return dict(matches=count,first=first)


def main():
    original=BASE/'original-trace'
    worker=BASE/'worker-trace'
    worker.mkdir(exist_ok=True)
    c=CoverageReader()
    tid=json.loads((BASE/'trace-task.json').read_text())['task']
    while True:
        t=c._api('tasks.get_by_id',{'task':tid})['task']
        keys={a['key'] for a in t['execution'].get('artifacts',[])}
        for i in (0,1):
            key=f'cohort3-pass-{i}'
            p=worker/f'matches-{i:02}.gz'
            record=BASE/f'first-difference-pass-{i}.json'
            if key in keys and not record.exists() and (original/'thresholds.json').exists() and len(json.loads((original/'thresholds.json').read_text()))>i:
                get(c,t,key,p)
                record.write_text(json.dumps(inspect_pair(original/p.name,p),indent=2))
                print(record,record.read_text(),flush=True)
        if 'cohort3-trace' in keys and (original/'reproduced.json').exists():
            get(c,t,'cohort3-trace',worker/'archive')
            with tarfile.open(worker/'archive') as tar:tar.extractall(worker,filter='data')
            break
        if t['status'] in ('failed','stopped'):raise RuntimeError(t['status'])
        time.sleep(30)
    l,r=[json.loads((d/'thresholds.json').read_text()) for d in (original,worker)]
    assert len(l)==len(r)==37
    sums=[0.,0.]
    rows=[]
    for i in range(1,36):
        a,b=l[i],r[i]
        for key in ('confidence','recall','tp'):assert a[key]==b[key]
        name=f'matches-{i:02}.gz'
        item=inspect_pair(original/name,worker/name)
        item.update(threshold=i,original=a,worker=b)
        for j,v in enumerate((a,b)):sums[j]+=float.fromhex(v['motp'])
        item['running_motp_sum']=[v.hex() for v in sums]
        rows.append(item)
    for j,d in enumerate((original,worker)):
        assert sums[j]/40==json.loads((d/'reproduced.json').read_text())['AMOTP']
    (BASE/'full-precision-threshold-comparison.json').write_text(json.dumps(rows,indent=2))
    print('compared',len(rows),'thresholds',flush=True)


if __name__=='__main__':main()
