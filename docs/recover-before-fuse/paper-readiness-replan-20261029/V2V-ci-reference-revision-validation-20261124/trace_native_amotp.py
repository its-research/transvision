"""Replay archived KITTI inputs privately and retain each matched binary64 contribution."""
import gzip
import importlib.util
import inspect
import json
import os
import struct
import sys
import textwrap
from pathlib import Path


def main(wrapper, source, archived, work):
    spec = importlib.util.spec_from_file_location("native_wrapper", wrapper)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    native = driver.load_native(source)
    root = work / "AB3DMOT"
    results = Path("results/v2v4real/rbf_vehicle")
    (root / results).mkdir(parents=True)
    data = root / results / "data_0"
    data.mkdir()
    for path in (archived / "AB3DMOT" / results / "data_0").glob("*.txt"):
        (data/path.name).symlink_to(path)
    (root / "scripts").symlink_to(archived / "AB3DMOT/scripts")
    os.chdir(root)
    # Cache the pure geometry calculation by the immutable input coordinates.
    # A short integer identifies each individual geometry to bound cache memory.
    from functools import lru_cache
    from operator import attrgetter
    coords = attrgetter('x','y','z','h','w','l','ry')
    boxes = []
    box_ids = {}
    def box_id(box):
        key = struct.pack('!7d', *coords(box))
        idx = box_ids.get(key)
        if idx is None:
            idx = len(boxes)
            box_ids[key] = idx
            boxes.append(box)
        return idx
    original_iou = native.iou
    @lru_cache(maxsize=None)
    def geometry(a,b):
        return original_iou(boxes[a],boxes[b],metric='iou_3d')
    def cached_iou(a,b,metric):
        assert metric=='iou_3d'
        return geometry(box_id(a),box_id(b))
    cls = native.trackingEvaluation
    original = textwrap.dedent(inspect.getsource(cls.compute3rdPartyMetrics))
    marker = "self.total_cost += 1-c"
    assert original.count(marker)==1
    # Match the indentation after dedenting the function from the class.
    indent = next(line[:len(line)-len(line.lstrip())] for line in original.splitlines() if marker in line)
    traced = original.replace(marker, "record(seq_idx,f,g[row],t[col],c,self.total_cost)\n"+indent+marker)
    env = dict(native.__dict__, iou=cached_iou)
    row = struct.Struct('>4i3d')
    calls = []
    handle = None
    def record(seq,frame,gt,pred,c,prior):
        handle.write(row.pack(seq,frame,gt.track_id,pred.track_id,c,1-c,prior))
    env['record'] = record
    exec(compile(traced, "<diagnostic compute3rdPartyMetrics>", "exec"),env)
    def compute(self,threshold=-10000,recall_thres=1.0):
        nonlocal handle
        i = len(calls)
        with gzip.open(work/f'matches-{i:02}.gz','wb',compresslevel=1) as handle:
            value = env['compute3rdPartyMetrics'](self,threshold,recall_thres)
        item=dict(pass_index=i,confidence=float(threshold).hex(),recall=float(recall_thres).hex(),
                  tp=int(self.tp),cost=float(self.total_cost).hex(),motp=float(self.MOTP).hex())
        calls.append(item)
        (work/'thresholds.json').write_text(json.dumps(calls,indent=2))
        print('TRACE_STEP',i,item,flush=True)
        return value
    cls.compute3rdPartyMetrics = compute
    result=native.evaluate('rbf_vehicle',native.mailpy.Mail(''),1,True,False,0.25,
                           evaluate_v2v4real=True,seq_eval_mode='all',v2v4real_split='val')
    archived_result=json.loads((archived/'backend-result.json').read_text())['metrics']
    assert result==archived_result,(result,archived_result)
    (work/'reproduced.json').write_text(json.dumps(result))


if __name__=='__main__':
    main(*(Path(x).resolve() for x in sys.argv[1:]))
