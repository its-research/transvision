"""Execute the frozen context and scorer functions on 16 disjoint row groups per unit."""
from collections import deque
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

WIDTH=16


def load(path):
    spec=importlib.util.spec_from_file_location(path.stem,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def serve(pipe,rank,kind,fn,weights,data):
    history=[]
    count=0
    try:
        while True:
            request=pipe.recv()
            if request is None:break
            result=[]
            if kind=='raw':
                first,rows,config,deadline=request
                assert len(history)==first
                for offset,row in enumerate(rows):
                    if offset%WIDTH==rank:
                        result.append((offset,fn(history,row,config,deadline)))
                    history.append(row)
                count+=len(result)
            else:
                import numpy as np
                start,end=request
                if start<end:
                    indices=np.arange(start,end,dtype=np.int64)
                    result=fn(weights,data,indices)
                    assert len(result)==end-start
                    count+=len(result)
            pipe.send((os.getpid(),count,result))
    except BaseException:
        pipe.send(traceback.format_exc())
        raise
    finally:
        pipe.close()


class Ranks:
    def __init__(self,unit,kind):
        self.unit=unit
        self.kind=kind
        self.rows=[0]*WIDTH
        self.pids=[]
        self.rounds=0
        self.children=[]

    def start(self,fn,weights=None,data=None):
        ctx=multiprocessing.get_context('fork')
        for rank in range(WIDTH):
            parent,child=ctx.Pipe()
            p=ctx.Process(target=serve,args=(child,rank,self.kind,fn,weights,data))
            p.start()
            child.close()
            self.children.append((p,parent))
        self.pids=[p.pid for p,_ in self.children]
        assert len(set(self.pids))==WIDTH

    def map(self,requests):
        assert len(self.children)==len(requests)==WIDTH
        for (_,pipe),req in zip(self.children,requests):pipe.send(req)
        out=[]
        for i,(process,pipe) in enumerate(self.children):
            while not pipe.poll(2):
                if not process.is_alive():raise RuntimeError(f'rank {i} exited {process.exitcode}')
            msg=pipe.recv()
            if isinstance(msg,str):raise RuntimeError(msg)
            pid,count,result=msg
            assert pid==process.pid and count>=self.rows[i]
            self.rows[i]=count
            out.append(result)
        self.rounds+=1
        if self.rounds==1 or self.rounds%8==0:self.step()
        return out

    def step(self):
        print('V2V_PAIR_STEP '+json.dumps(dict(unit=self.unit,stage=self.kind,round=self.rounds,
            pids=self.pids,rows=self.rows,computed_rows=sum(self.rows))),flush=True)

    def close(self,success):
        try:
            if success:
                for _,pipe in self.children:pipe.send(None)
            else:
                for p,_ in self.children:
                    if p.is_alive():p.terminate()
        finally:
            for p,pipe in self.children:p.join();pipe.close()
        if success:
            assert len(self.children)==WIDTH and all(p.exitcode==0 for p,_ in self.children) and all(self.rows)
            self.step()


def raw_adapter(module,ranks):
    original=module.load_frozen_database_oracle
    def bind(path):
        oracle=original(path)
        frozen_check=oracle.verify_database
        frozen_context=oracle.expected_context
        def verify(db,db_sha,admission,**kwargs):
            frame=admission.frame
            batch=[]
            ready=deque()
            def remember(delivery):
                rows=frame(delivery)
                batch.extend(rows)
                return rows
            def expected(previous,current,config,decision):
                if not ready:
                    first=len(previous)
                    compact=[dict(mean=r['mean'],state_us=r['state_us'],node={k:r['node'][k] for k in ('arrival_us','source_id','frame_id')}) for r in batch]
                    parts=ranks.map([(first,compact,config,decision)]*WIDTH)
                    ordered=sorted(pair for part in parts for pair in part)
                    assert [i for i,_ in ordered]==list(range(len(batch)))
                    for offset,ctx in ordered:ready.append((first+offset,batch[offset],ctx))
                    batch.clear()
                index,row,result=ready.popleft()
                assert row is current and index==len(previous) and result[-1]==index
                return result
            ranks.start(frozen_context)
            oracle.expected_context=expected
            admission.frame=remember
            result=frozen_check(db,db_sha,admission,**kwargs)
            assert not ready and not batch and sum(ranks.rows)==result['rows']
            return result
        oracle.verify_database=verify
        return oracle
    module.load_frozen_database_oracle=bind


def factor_adapter(module,ranks):
    # Keep the original 64-row calls, their row order, and the parent's SQL validation.
    original=importlib.util.module_from_spec
    def module_from_spec(spec):
        ref=original(spec)
        if spec.name!='independent_float64_reference':return ref
        loader=spec.loader
        def execute(target):
            loader.exec_module(target)
            frozen=target.reference
            buffered={}
            def reference(weights,data,indices):
                start=int(indices[0]);n=len(data['features'])
                assert indices.tolist()==list(range(start,min(start+64,n))) and start%64==0
                if not ranks.children:ranks.start(frozen,weights,data)
                if start not in buffered:
                    assert not buffered
                    req=[(min(start+64*i,n),min(start+64*(i+1),n)) for i in range(WIDTH)]
                    for (a,b),logits in zip(req,ranks.map(req)):
                        if a!=b:buffered[a]=logits
                return buffered.pop(start)
            target.reference=reference
        spec.loader=SimpleNamespace(exec_module=execute)
        return ref
    module.importlib=SimpleNamespace(util=SimpleNamespace(
        spec_from_file_location=importlib.util.spec_from_file_location,module_from_spec=module_from_spec))


def main():
    unit,kind,filename=sys.argv[1:4]
    path=Path(filename).resolve()
    sys.argv=[str(path),*sys.argv[4:]]
    sys.path.insert(0,str(path.parent))
    ranks=Ranks(int(unit),kind)
    success=False
    try:
        if kind=='raw':
            m=load(path)
            raw_adapter(m,ranks)
            m.main()
        else:
            assert kind=='factors'
            import ast
            body=ast.parse(path.read_text())
            guard=body.body.pop()
            assert isinstance(guard,ast.If) and ast.unparse(guard.test)=="__name__ == '__main__'"
            m=load(path)
            factor_adapter(m,ranks)
            exec(compile(ast.Module(body=guard.body,type_ignores=[]),str(path),'exec'),m.__dict__)
        success=True
    finally:ranks.close(success)
    out=Path(sys.argv[sys.argv.index('--output')+1])
    report=json.loads(out.read_bytes())
    assert sum(ranks.rows)==report['rows']
    report['parallel_execution']=dict(unit=int(unit),stage=kind,pids=ranks.pids,rows_by_rank=ranks.rows,
        processes=WIDTH,entry_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    out.write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':main()
