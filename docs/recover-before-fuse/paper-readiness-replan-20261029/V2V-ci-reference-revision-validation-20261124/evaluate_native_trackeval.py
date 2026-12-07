"""Auxiliary BEV TrackEval metrics from hash-bound official native KITTI inputs."""
import hashlib
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def load_engine(root):
    for name in ('trackeval','trackeval.metrics'):
        m=types.ModuleType(name);m.__path__=[];sys.modules[name]=m
    for name,rel in [('_timing','_timing.py'),('utils','utils.py'),('metrics._base_metric','metrics/_base_metric.py'),('metrics.hota','metrics/hota.py'),('metrics.identity','metrics/identity.py')]:
        s=importlib.util.spec_from_file_location('trackeval.'+name,root/rel)
        m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)
    return sys.modules['trackeval.metrics.hota'].HOTA(),sys.modules['trackeval.metrics.identity'].Identity({'THRESHOLD':.5,'PRINT_CONFIG':False})

def read(path,n):
    frames=[[] for _ in range(n)]
    with path.open() as stream:
        for line in stream:
            f=line.split();frame,tid=map(int,f[:2]);assert 0<=frame<n and f[2]=='Car'
            h,w,l,x,y,z,yaw=map(float,f[10:17])
            assert min(h,w,l)>0 and np.isfinite([h,w,l,x,y,z,yaw]).all()
            c,s=np.cos(yaw),np.sin(yaw)
            offsets=np.array([[l/2,w/2],[l/2,-w/2],[-l/2,-w/2],[-l/2,w/2]])
            poly=offsets@np.array([[c,-s],[s,c]])+np.array([x,z])
            frames[frame].append((tid,poly))
    for rows in frames:assert len({r[0] for r in rows})==len(rows)
    return frames

def run(group,root,input_manifest=None):
    import shapely
    start=time.monotonic()
    meta=json.loads((input_manifest or root/'inputs.json').read_text())[str(group)]
    base=root/f'cohort{group}'
    for name,sha in meta['files'].items():assert digest(base/name)==sha
    hota,identity=load_engine(root/'trackeval')
    hs,ids,sufficient={},{},{}
    for sid,n in meta['frames'].items():
        gt=read(base/f'gt/{sid}.txt',n);pr=read(base/f'pred/{sid}.txt',n)
        gm={v:i for i,v in enumerate(sorted({r[0] for f in gt for r in f}))}
        pm={v:i for i,v in enumerate(sorted({r[0] for f in pr for r in f}))}
        similarities=[]
        for frame,(g,p) in enumerate(zip(gt,pr)):
            scores=np.zeros((len(g),len(p)))
            if g and p:
                a=shapely.polygons(np.array([r[1] for r in g]));b=shapely.polygons(np.array([r[1] for r in p]))
                # Bounding boxes prune only disjoint pairs, which have zero IoU.
                ab,bb=shapely.bounds(a),shapely.bounds(b)
                mask=(ab[:,None,0]<=bb[None,:,2])&(ab[:,None,2]>=bb[None,:,0])&(ab[:,None,1]<=bb[None,:,3])&(ab[:,None,3]>=bb[None,:,1])
                ii,jj=np.nonzero(mask)
                area=shapely.area(shapely.intersection(a[ii],b[jj]))
                scores[ii,jj]=area/(shapely.area(a[ii])+shapely.area(b[jj])-area)
            similarities.append(scores)
            if frame%50==0:print('TRACKEVAL_STEP',group,sid,frame,n,os.getpid(),flush=True)
        data=dict(num_timesteps=n,num_gt_ids=len(gm),num_tracker_ids=len(pm),num_gt_dets=sum(map(len,gt)),num_tracker_dets=sum(map(len,pr)),
                  gt_ids=[np.array([gm[r[0]] for r in f],dtype=int) for f in gt],
                  tracker_ids=[np.array([pm[r[0]] for r in f],dtype=int) for f in pr],similarity_scores=similarities)
        hs[sid]=hota.eval_sequence(data);ids[sid]=identity.eval_sequence(data)
        sufficient[sid]=dict(
            gt_objects=data['num_gt_dets'],predicted_objects=data['num_tracker_dets'],
            HOTA={k:hs[sid][k].tolist() for k in ('HOTA_TP','HOTA_FN','HOTA_FP','AssA','AssPr','AssRe','LocA')},
            Identity={k:int(ids[sid][k]) for k in ('IDTP','IDFN','IDFP')})
        print('SEQUENCE_DONE',group,sid,n,flush=True)
    h=hota.combine_sequences(hs);i=identity.combine_sequences(ids)
    def values(h,i):return {**{k:float(np.mean(h[k])) for k in ('HOTA','AssA','DetA')},'IDF1':float(i['IDF1'])}
    result=dict(group=group,metrics=values(h,i),per_sequence={s:values(hs[s],ids[s]) for s in hs},
                sufficient_by_sequence=sufficient,
                input=meta,seconds=time.monotonic()-start,protocol='auxiliary_BEV_IoU_HOTA_0.05_to_0.95_Identity_0.5',
                frames=sum(meta['frames'].values()),runtime=dict(numpy=np.__version__,shapely=shapely.__version__))
    (root/f'trackeval-{group}.json').write_text(json.dumps(result,indent=2))
    return result

if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else None)
