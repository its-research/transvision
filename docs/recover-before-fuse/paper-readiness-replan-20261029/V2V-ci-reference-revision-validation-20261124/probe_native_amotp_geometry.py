"""Record geometry intermediates for archived KITTI box pairs as binary64 hex."""
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np


def probe(wrapper,source,pairs):
    spec=importlib.util.spec_from_file_location('wrapper',wrapper)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.load_native(source)
    geom=sys.modules['AB3DMOT_libs.dist_metrics']
    box=sys.modules['AB3DMOT_libs.box']
    def bits(values):
        return [float(v).hex() for v in np.asarray(values).flat]
    result=[]
    for pair in pairs:
        stages={}
        boxes=[]
        for label,fields in zip(('gt','prediction'),pair):
            h,w,l,x,y,z,ry=map(float,fields.split()[10:17])
            b=box.Box3D(x=x,y=y,z=z,h=h,w=w,l=l,ry=ry)
            boxes.append(b)
            stages[label+'_input']=bits([h,w,l,x,y,z,ry])
            rot=box.roty(ry)
            stages[label+'_rotation']=bits(rot)
            offsets=np.array([[l/2,l/2,-l/2,-l/2,l/2,l/2,-l/2,-l/2],
                             [0,0,0,0,-h,-h,-h,-h],[w/2,-w/2,-w/2,w/2,w/2,-w/2,-w/2,w/2]])
            stages[label+'_rotated_offsets']=bits(np.dot(rot,offsets))
            stages[label+'_corners']=bits(box.Box3D.box2corners3d_camcoord(b))
        a,b=boxes
        bottoms=geom.compute_bottom(a,b)
        vertices,area=geom.convex_hull_intersection(*bottoms)
        stages['clipped_polygon']=bits(vertices) if vertices is not None else []
        stages['hull_area']=bits(area)
        height=geom.compute_height(a,b)
        stages['height']=bits(height)
        intersection=area*height
        stages['intersection_volume']=bits(intersection)
        stages['union_volume']=bits(a.w*a.l*a.h+b.w*b.l*b.h-intersection)
        iou=geom.iou(a,b,metric='iou_3d')
        stages['iou']=bits(iou)
        stages['cost']=bits(1-iou)
        result.append(stages)
    return result


if __name__=='__main__':
    wrapper,source,pairs,output=map(Path,sys.argv[1:])
    output.write_text(json.dumps(probe(wrapper,source,json.loads(pairs.read_text())),indent=2))
