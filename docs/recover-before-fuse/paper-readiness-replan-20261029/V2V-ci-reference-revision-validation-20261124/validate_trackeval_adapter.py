"""Independent controls for KITTI adaptation and the pinned auxiliary metrics."""
import importlib.util
import json
import math
import tempfile
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon


def validate(root):
    spec=importlib.util.spec_from_file_location('auxiliary',root/'evaluate.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    hota,identity=m.load_engine(root/'trackeval')
    cases={}
    for name,pids,sims,expected in [
        ('perfect',[[0],[0]],[np.ones((1,1))]*2,(1.,1.,1.,1.)),
        ('identity_switch',[[0],[1]],[np.ones((1,1))]*2,(math.sqrt(.5),.5,1.,.5)),
        ('empty',[[],[]],[np.zeros((1,0))]*2,(0.,0.,0.,0.))]:
        data=dict(num_timesteps=2,num_gt_ids=1,num_tracker_ids=len({i for r in pids for i in r}),
                  num_gt_dets=2,num_tracker_dets=sum(map(len,pids)),gt_ids=[np.array([0])]*2,
                  tracker_ids=[np.array(r,dtype=int) for r in pids],similarity_scores=sims)
        a,b=hota.eval_sequence(data),identity.eval_sequence(data)
        result=tuple(float(np.mean(a[k])) for k in ('HOTA','AssA','DetA'))+(float(b['IDF1']),)
        assert np.allclose(result,expected,rtol=0,atol=1e-15),(name,result)
        cases[name]=result
    # Independent scalar KITTI camera x-z corner transform, including yaw sign.
    with tempfile.TemporaryDirectory() as temp:
        p=Path(temp)/'boxes.txt'
        line='1 9 Car 0 0 0 0 0 0 0 1.7 2.1 4.3 8.5 0 -2.2 0.73 0.5\n'
        p.write_text(line)
        frames=m.read(p,3);assert not frames[0] and not frames[2] and frames[1][0][0]==9
        poly=frames[1][0][1];ref=[]
        for x,z in [(2.15,1.05),(2.15,-1.05),(-2.15,-1.05),(-2.15,1.05)]:
            ref.append([math.cos(.73)*x+math.sin(.73)*z+8.5,-math.sin(.73)*x+math.cos(.73)*z-2.2])
        assert np.allclose(poly,ref,rtol=0,atol=2e-15)
        assert math.isclose(Polygon(poly).area,2.1*4.3,rel_tol=1e-14)
        p.write_text(line+line)
        try:m.read(p,3)
        except AssertionError:pass
        else:raise AssertionError('duplicate IDs accepted')
    return dict(golden_cases=cases,geometry_scalar_parity=True,empty_frames_retained=True,duplicate_id_rejected=True)
